"""
Speedrun training harness.

Trains for a fixed wall-clock budget on the STEM mix (see prepare_data.py), then reports
bits-per-byte on the fixed held-out val set of each source. Every experiment is judged by
the weighted val BPB this prints at the end, and the result is appended to results/pretrain.jsonl.

Usage: python train.py --name=baseline --time_budget_min=45 [--any_config_field=value ...]
"""
from dataclasses import asdict, dataclass, field, fields
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from model import Transformer, TransformerConfig, cap_gpu_memory

ROOT = Path(__file__).parent.parent
# The pretraining data tokenized with each tokenizer, for scoring a checkpoint on val text in its own tokens
TOKENIZED = {"tokenizer/stem32k.json": ROOT / "data/tokenized", "tokenizer/stem32k-v2.json": ROOT / "data/tokenized-v2"}


@dataclass
class Config:
    name: str = "debug"
    time_budget_min: float = 45.0  # training wall-clock budget, excludes evaluation
    # Count the process's startup (imports, model and data loading) toward the budget, as the 24-hour runs should.
    # Off by default so speedruns stay comparable with the earlier ones, which counted training steps only.
    count_startup: bool = False
    # If > 0, train for this many tokens instead, with the schedules following tokens rather than time: compares
    # architectures at equal data when one is slower for reasons that don't matter (an unoptimized kernel)
    token_budget_M: float = 0.0
    data_dir: str = str(ROOT / "data/tokenized")
    mix: dict = field(default_factory=lambda: {"fineweb-edu": 0.7, "finemath": 0.3})
    vocab_size: int = 32_768
    # model
    model_dim: int = 512
    num_layers: int = 12
    num_heads: int = 8
    num_kv_heads: int = 0  # 0 means standard multi-head attention
    qk_norm: bool = False
    zero_init_residual: bool = False
    tie_embeddings: bool = True
    activation: str = "swiglu"
    mlp_dim: int = 0
    embed_dim: int = 0
    loop_start: int = 0
    loop_end: int = 0
    num_loops: int = 1
    logit_softcap: float = 0.0
    embed_skip: bool = False
    value_residual: bool = False
    dense_value_residual: bool = False
    free_value_residual: bool = False
    moe_experts: int = 0
    moe_top_k: int = 2
    dynamic_value_residual: bool = False
    tokenizer: str = "tokenizer/stem32k.json"  # the one data_dir was tokenized with; stored in the model's config
    mixer: str = "attention"  # or "recurrent" or "deltanet" (model.py)
    attention_layers: list = field(default_factory=list)  # with mixer=recurrent, the layers that keep attention
    bigram_rows: int = 0
    align_starts: bool = False  # start every training window at a document boundary
    parallel_block: bool = False  # model.py TransformerConfig.parallel_block
    # speed only (the same training, computed faster)
    sampled_on_cpu: bool = False  # pick the sampled softmax's candidates with the batch on the CPU: no GPU sync per micro-batch
    compile_loss: bool = False  # compile the full-softmax head and loss together, so the fp32 logits aren't materialized
    # optimization
    batch_size: int = 16
    seq_len: int = 512
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_accum: int = 1  # micro-batches per optimizer step, the effective batch is batch_size * grad_accum
    grad_clip: float = 1.0
    # Schedules are [[progress, value], ...], where each value applies from that fraction of the budget onward.
    # The micro-batch shrinks as seq_len grows, so the tokens per micro-batch (and memory) stay about constant.
    seq_schedule: list = field(default_factory=list)
    accum_schedule: list = field(default_factory=list)
    # The val BPB score's sources and weights; empty uses mix. Keeping it at the default mix lets runs with different
    # training data be compared on the same val text
    eval_mix: dict = field(default_factory=dict)
    eval_also: list = field(default_factory=list)  # other sources whose val BPB is reported but not in the score
    mix_schedule: list = field(default_factory=list)  # [[progress, {source: weight}], ...], the training mix by stage; val BPB uses eval_mix
    beta2: float = 0.999
    muon_lr: float = 0.0  # if > 0, 2D hidden layer weights use Muon at this LR, everything else stays on AdamW
    muon_momentum: float = 0.95
    polar_express: bool = False  # Muon orthogonalizes with Polar Express's per-iteration coefficients
    normuon_beta2: float = 0.0  # if > 0, NorMuon's per-neuron normalization of Muon's update (0.95 in the paper)
    muon_momentum_start: float = 0.0  # if > 0, Muon momentum ramps from this to muon_momentum over the first 300 steps
    warmup_steps: int = 0
    warmdown_frac: float = 0.0  # fraction of the time budget spent linearly decaying the LR to min_lr_frac
    min_lr_frac: float = 0.0  # final LR as a fraction of the peak LR
    ema_start_frac: float = 0.0  # if > 0, average the weights after this fraction of the budget and evaluate those
    ema_decay: float = 0.999
    # speed
    compile: bool = False
    # eval
    eval_seq_len: int = 512  # fixed across experiments so BPB numbers stay comparable
    eval_batch_size: int = 32
    eval_max_tokens: int = 2_000_000  # per source
    sampled_k: int = 0  # if > 0, score each batch's targets plus this many random tokens instead of the full vocab
    sampled_until: float = 0.7  # fraction of the budget after which training uses the full softmax again
    untie_at: float = 0.0  # if > 0, give the output head its own copy of the embedding at this fraction of the budget
    # AdamW LRs for the token embedding and, when untied, the output head; 0 uses lr
    embed_lr: float = 0.0
    head_lr: float = 0.0
    # distillation: a Hugging Face causal LM with the same tokenizer as the data; its forward passes count against the budget
    teacher: str = ""  # path under the repo root, e.g. data/teachers/SmolLM2-360M; empty trains without a teacher
    distill_alpha: float = 0.5  # loss = alpha * KL(teacher || student) + (1 - alpha) * cross-entropy on the next token
    distill_temp: float = 1.0  # softmax temperature for both distributions in the KL term
    log_every: int = 50
    eval_every_min: float = 0.0  # if > 0, also report val BPB during training
    ckpt_every_min: float = 0.0  # if > 0, save a resumable checkpoint to training_runs/<name>/latest.pt
    resume: bool = False  # continue from training_runs/<name>/latest.pt
    # Warmdown data tests (RESEARCH.md, Measurement 3): one run trains to the start of the warmdown and saves there with
    # stop_at=0.6 (training_runs/<name>/stop.pt, no final eval); each candidate then starts from that file with
    # init_from and its own warmdown mix (mix_schedule from 0.6), so candidates differ only in how they end
    stop_at: float = 0.0  # if > 0, save stop.pt and end once this fraction of the budget is used
    init_from: str = ""  # a stop.pt to continue from: weights, optimizer state, step, tokens, time and data order
    seed: int = 1337


def process_age_s() -> float:
    """Seconds since this process started (Linux), so startup counts toward a time budget."""
    start_ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])  # field 22, starttime
    return float(Path("/proc/uptime").read_text().split()[0]) - start_ticks / os.sysconf("SC_CLK_TCK")


# Settings a run started with init_from must share with the run that saved stop.pt: the model, and everything that
# sets the step's learning rate or the budget's length (the warmdown has to continue the same schedule)
INIT_FROM_SAME = ["vocab_size", "model_dim", "num_layers", "num_heads", "num_kv_heads", "qk_norm", "tie_embeddings",
                  "activation", "mlp_dim", "embed_dim", "loop_start", "loop_end", "num_loops", "value_residual", "dense_value_residual", "free_value_residual", "dynamic_value_residual",
                  "time_budget_min", "token_budget_M", "lr", "muon_lr", "embed_lr", "head_lr", "warmup_steps",
                  "warmdown_frac", "beta2", "weight_decay", "tokenizer", "count_startup"]


def check_init_from(saved: dict, cfg) -> None:
    current = asdict(cfg)
    different = [f"{k}: {saved[k]} vs {current[k]}" for k in INIT_FROM_SAME if k in saved and k in current
                 and saved[k] != current[k]]
    # A shorter warmdown is the same schedule up to the save point if its decay starts there or later (the LR is
    # constant until then in both)
    if (saved.get("warmdown_frac") != current["warmdown_frac"] and 0 < current["warmdown_frac"] < saved["warmdown_frac"]
            and 1 - current["warmdown_frac"] >= saved.get("stop_at", 1) - 1e-9):
        different = [d for d in different if not d.startswith("warmdown_frac:")]
    if different:
        raise ValueError("init_from needs the same model and schedule as the run that saved it: " + "; ".join(different))
    if saved.get("stop_at", 0) <= 0:
        raise ValueError("init_from expects a stop.pt saved with stop_at")


def parse_args(cls=Config):
    """Fills a config dataclass from --field=value arguments (JSON for dict, list and bool fields)."""
    cfg = cls()
    types = {f.name: f.type for f in fields(cls)}
    for arg in sys.argv[1:]:
        key, value = arg.removeprefix("--").split("=", 1)
        if key not in types:
            raise ValueError(f"Unknown config field {key}")
        current = getattr(cfg, key)
        setattr(cfg, key, json.loads(value) if isinstance(current, (dict, list, bool)) else type(current)(value))
    return cfg


class MixedSource:
    """Samples random windows from several memmapped token files with fixed mixture weights."""

    def __init__(self, data_dir: str, mix: dict, seed: int, align_starts: bool = False):
        self.names = list(mix)
        self.weights = np.array([mix[n] for n in self.names], dtype=np.float64)
        self.weights /= self.weights.sum()
        self.data = {n: np.memmap(Path(data_dir) / n / "train.bin", dtype=np.uint16, mode="r") for n in self.names}
        self.rng = np.random.default_rng(seed)
        # Every document starts with <|endoftext|>, which has token id 0
        self.doc_starts = {n: np.flatnonzero(a == 0) for n, a in self.data.items()} if align_starts else None

    def set_mix(self, mix: dict):
        self.weights = np.array([mix[n] for n in self.names], dtype=np.float64)
        self.weights /= self.weights.sum()

    def get_batch(self, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch = self.cpu_batch(batch_size, seq_len).to("cuda", non_blocking=True)
        return batch[:, :-1], batch[:, 1:]

    def cpu_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """(batch_size, seq_len + 1) token windows in pinned CPU memory."""
        sources = self.rng.choice(len(self.names), size=batch_size, p=self.weights)
        rows = []
        for s in sources:
            arr = self.data[self.names[s]]
            if self.doc_starts is None:
                i = self.rng.integers(0, len(arr) - seq_len - 1)
            else:
                starts = self.doc_starts[self.names[s]]
                i = min(starts[self.rng.integers(0, len(starts))], len(arr) - seq_len - 1)
            rows.append(arr[i:i + seq_len + 1])
        return torch.from_numpy(np.stack(rows).astype(np.int64)).pin_memory()


class BatchFeeder:
    """Micro-batches for the training loop: windows from a MixedSource and, for the sampled softmax with
    sampled_on_cpu, the candidate rows (the batch's targets plus k random ids, sorted and unique) with the targets
    mapped to positions in them, all computed on the CPU so the GPU never waits on a data-dependent size. (Building the
    next micro-batch on a background thread was 3% slower in a 5-minute check: the thread competes for the GIL.)"""

    def __init__(self, data: MixedSource, cfg):
        self.data, self.cfg = data, cfg
        self.rng = np.random.default_rng(cfg.seed + 1)  # separate from the data's, so window order doesn't change

    def build(self, batch_size: int, seq_len: int, sampled: bool):
        batch = self.data.cpu_batch(batch_size, seq_len)
        if not sampled:
            return batch, None, None
        targets = batch[:, 1:].numpy()
        candidates = np.unique(np.concatenate([targets.ravel(),
                                               self.rng.integers(0, self.cfg.vocab_size, self.cfg.sampled_k)]))
        mapped = np.searchsorted(candidates, targets)
        return batch, torch.from_numpy(candidates).pin_memory(), torch.from_numpy(mapped).pin_memory()

    def get(self, batch_size: int, seq_len: int, sampled: bool):
        """(inputs, targets, candidates or None) on the GPU; targets index into candidates when they're given."""
        batch, candidates, mapped = self.build(batch_size, seq_len, sampled and self.cfg.sampled_on_cpu)
        batch = batch.to("cuda", non_blocking=True)
        if candidates is None:
            return batch[:, :-1], batch[:, 1:], None
        return batch[:, :-1], mapped.to("cuda", non_blocking=True), candidates.to("cuda", non_blocking=True)


@torch.no_grad()
def evaluate_bpb(model, cfg: Config) -> dict:
    """
    Exact bits-per-byte on each source's val set (or its first eval_max_tokens tokens).
    Windows overlap by one token so every token after the first is predicted exactly once,
    which means summed loss in bits divided by the val text's UTF-8 byte count is the true BPB.
    """
    model.eval()
    results = {}
    eval_mix = cfg.eval_mix or cfg.mix
    for name in list(eval_mix) + [n for n in cfg.eval_also if n not in eval_mix]:
        meta = json.loads((Path(cfg.data_dir) / name / "meta.json").read_text())
        val = np.memmap(Path(cfg.data_dir) / name / "val.bin", dtype=np.uint16, mode="r")
        n = min(len(val), cfg.eval_max_tokens)
        # bytes covered by the evaluated prefix (proportional estimate when truncated)
        n_bytes = meta["val_bytes"] * (n / len(val))
        L = cfg.eval_seq_len
        starts = list(range(0, n - 1, L))
        total_nats = 0.0
        for b in range(0, len(starts), cfg.eval_batch_size):
            chunk = starts[b:b + cfg.eval_batch_size]
            ends = [min(s + L + 1, n) for s in chunk]
            width = max(e - s for s, e in zip(chunk, ends))
            x = torch.zeros(len(chunk), width, dtype=torch.long)
            mask = torch.zeros(len(chunk), width - 1, dtype=torch.bool)
            for j, (s, e) in enumerate(zip(chunk, ends)):
                x[j, :e - s] = torch.from_numpy(val[s:e].astype(np.int64))
                mask[j, :e - s - 1] = True
            x, mask = x.cuda(), mask.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1])
            loss = F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
            total_nats += (loss * mask.flatten()).sum().item()
        results[name] = total_nats / math.log(2) / n_bytes
    weights = {n: w / sum(eval_mix.values()) for n, w in eval_mix.items()}
    results["weighted"] = sum(weights[n] * results[n] for n in eval_mix)
    model.train()
    return results


def distill_loss(logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, alpha: float,
                 temp: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the mixed distillation loss and the plain cross-entropy (for logging)."""
    logits, teacher_logits = logits.float().flatten(0, 1), teacher_logits.float().flatten(0, 1)
    ce = F.cross_entropy(logits, targets.flatten())
    kl = F.kl_div(F.log_softmax(logits / temp, -1), F.log_softmax(teacher_logits / temp, -1), log_target=True,
                  reduction="batchmean") * temp ** 2
    return alpha * kl + (1 - alpha) * ce, ce


class BatchedMuon(torch.optim.Optimizer):
    """
    torch.optim.Muon's update (Nesterov momentum, then 5 quintic Newton-Schulz iterations in bf16 to orthogonalize it,
    with the LR scaled by the matrix shape), but matrices of the same shape are orthogonalized together with batched
    matmuls instead of one at a time, which keeps the GPU much busier on small matrices. The state and param group
    keys match torch.optim.Muon's, so checkpoints from either load into the other.
    """
    # Polar Express (Amsel et al. 2025, arXiv 2505.16932, Algorithm 1): a minimax-optimal quintic per iteration, each
    # but the last divided by 1.01, 1.01^3, 1.01^5 for stability, on an input normalized to 1/1.01 of its norm
    POLAR_EXPRESS = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
                     (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
                     (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
                     (3.3184196573706015, -2.488488024314874, 0.51004894012372),
                     (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
                     (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
                     (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
                     (1.875, -1.25, 0.375)]

    def __init__(self, params, lr: float, weight_decay: float = 0.0, momentum: float = 0.95, nesterov: bool = True,
                 ns_coefficients: tuple = (3.4445, -4.7750, 2.0315), eps: float = 1e-7, ns_steps: int = 5,
                 adjust_lr_fn: str | None = None, polar_express: bool = False, normuon_beta2: float = 0.0):
        """polar_express: Polar Express's per-iteration coefficients instead of the fixed quintic. normuon_beta2 > 0:
        NorMuon (Li et al. 2025, arXiv 2510.05491, Algorithm 1): each row (output neuron) of the orthogonalized update
        is divided by the square root of an EMA of its mean square, then the whole update is rescaled to RMS 0.2 * lr
        (this replaces adjust_lr_fn)."""
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                                      ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps,
                                      adjust_lr_fn=adjust_lr_fn, polar_express=polar_express,
                                      normuon_beta2=normuon_beta2))

    @staticmethod
    def polar_express(x: torch.Tensor, steps: int, eps: float) -> torch.Tensor:
        """Polar Express on a batch of matrices (batch, rows, cols) with rows <= cols, in bf16."""
        table = BatchedMuon.POLAR_EXPRESS
        table = [(a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5) for a, b, c in table[:-1]] + [table[-1]]
        x = x.bfloat16()
        x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + eps)
        for a, b, c in table[:steps] + [table[-1]] * max(0, steps - len(table)):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
        return x

    @staticmethod
    def orthogonalize(x: torch.Tensor, coefficients: tuple, steps: int, eps: float) -> torch.Tensor:
        """Newton-Schulz on a batch of matrices (batch, rows, cols) with rows <= cols, in bf16."""
        a, b, c = coefficients
        x = x.bfloat16()
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
        for _ in range(steps):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
        return x

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            buffers = [self.state[p].setdefault("momentum_buffer", torch.zeros_like(p)) for p in params]
            torch._foreach_lerp_(buffers, grads, 1 - group["momentum"])
            updates = torch._foreach_lerp(grads, buffers, group["momentum"]) if group["nesterov"] else buffers
            if group["weight_decay"]:
                torch._foreach_mul_(params, 1 - group["lr"] * group["weight_decay"])
            shapes = {}
            for i, p in enumerate(params):
                shapes.setdefault(tuple(p.shape), []).append(i)
            for (rows, cols), index in shapes.items():
                batch = torch.stack([updates[i] for i in index])
                tall = rows > cols
                if group.get("polar_express"):
                    ortho = self.polar_express(batch.mT if tall else batch, group["ns_steps"], group["eps"])
                else:
                    ortho = self.orthogonalize(batch.mT if tall else batch, group["ns_coefficients"],
                                               group["ns_steps"], group["eps"])
                if tall:
                    ortho = ortho.mT
                if group.get("normuon_beta2", 0) > 0:
                    beta2 = group["normuon_beta2"]
                    ortho = ortho.float()
                    second = [self.state[params[i]].setdefault("row_second_moment",
                                                               torch.zeros(rows, 1, device=ortho.device))
                              for i in index]
                    moment = torch.stack(second)
                    moment.lerp_(ortho.square().mean(dim=-1, keepdim=True), 1 - beta2)
                    for buffer, value in zip(second, moment.unbind()):
                        buffer.copy_(value)
                    ortho = ortho / (moment.sqrt() + 1e-8)
                    # per matrix: RMS 0.2 * lr, as match_rms_adamw gives an orthogonal update
                    ortho = ortho * (0.2 * math.sqrt(rows * cols) / ortho.norm(dim=(-2, -1), keepdim=True))
                    torch._foreach_add_([params[i] for i in index], list(ortho.unbind()), alpha=-group["lr"])
                    continue
                if group["adjust_lr_fn"] == "match_rms_adamw":
                    lr = group["lr"] * 0.2 * math.sqrt(max(rows, cols))
                elif group["adjust_lr_fn"] in (None, "original"):
                    lr = group["lr"] * math.sqrt(max(1, rows / cols))
                else:
                    lr = group["lr"]
                torch._foreach_add_([params[i] for i in index], list(ortho.unbind()), alpha=-lr)


def build_optimizers(model, cfg: Config) -> list[tuple[torch.optim.Optimizer, float]]:
    """Returns (optimizer, base LR) pairs. Embeddings, the output projection and the 1D RMSNorm scales always use AdamW."""
    groups = {"embedding": [], "vocab_projection": [], "other": []}
    muon_params = []
    for name, p in model.named_parameters():
        use_muon = (cfg.muon_lr > 0 and p.ndim == 2
                    and "embedding" not in name and "vocab_projection" not in name)
        if use_muon:
            muon_params.append(p)
        else:
            groups["embedding" if "embedding" in name else "vocab_projection" if "vocab_projection" in name
                   else "other"].append(p)
    # SFT and RL configs have no embed_lr or head_lr, and use lr throughout
    embed_lr, head_lr = getattr(cfg, "embed_lr", 0.0), getattr(cfg, "head_lr", 0.0)
    lrs = {"embedding": embed_lr or cfg.lr, "vocab_projection": head_lr or cfg.lr, "other": cfg.lr}
    # Each group keeps its own base LR, which the schedule scales
    adamw_groups = [{"params": ps, "lr": lrs[k], "base_lr": lrs[k]} for k, ps in groups.items() if ps]
    adamw_params = [p for ps in groups.values() for p in ps]
    optimizers = [(torch.optim.AdamW(adamw_groups, lr=cfg.lr, weight_decay=cfg.weight_decay,
                                     betas=(0.9, cfg.beta2), fused=True), cfg.lr)]
    if muon_params:
        # match_rms_adamw scales the update to 0.2 * lr per entry, so LRs are on a similar scale to AdamW
        optimizers.append((BatchedMuon(muon_params, lr=cfg.muon_lr, weight_decay=0.0,
                                       momentum=cfg.muon_momentum, adjust_lr_fn="match_rms_adamw",
                                       polar_express=getattr(cfg, "polar_express", False),
                                       normuon_beta2=getattr(cfg, "normuon_beta2", 0.0)),
                           cfg.muon_lr))
    print(f"AdamW: {sum(p.numel() for p in adamw_params) / 1e6:.1f}M params, "
          f"Muon: {sum(p.numel() for p in muon_params) / 1e6:.1f}M params")
    return optimizers


def stage_value(schedule: list, progress: float, default: int) -> int:
    """Returns the value of the last schedule stage that has started, or default without a schedule."""
    value = default
    for start, stage in schedule:
        if progress >= start:
            value = stage
    return value


def lr_schedule(step: int, progress: float, cfg: Config) -> float:
    """LR multiplier: linear warmup over steps, then constant, then linear decay to min_lr_frac over the
    last warmdown_frac of the wall-clock budget (time based, since runs have a fixed time budget)"""
    warmup = min(1.0, (step + 1) / cfg.warmup_steps) if cfg.warmup_steps > 0 else 1.0
    if cfg.warmdown_frac > 0:
        warmdown = min(1.0, (1.0 - progress) / cfg.warmdown_frac)
        warmdown = cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * max(warmdown, 0.0)
    else:
        warmdown = 1.0
    return warmup * max(warmdown, 0.0)


def main():
    cfg = parse_args()
    cap_gpu_memory()
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = ROOT / "training_runs" / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir))

    model_cfg = TransformerConfig(vocab_size=cfg.vocab_size, model_dim=cfg.model_dim,
                                  num_layers=cfg.num_layers, num_heads=cfg.num_heads, num_kv_heads=cfg.num_kv_heads,
                                  max_seq_len=max(cfg.seq_len, cfg.eval_seq_len),
                                  qk_norm=cfg.qk_norm, zero_init_residual=cfg.zero_init_residual,
                                  tie_embeddings=cfg.tie_embeddings, activation=cfg.activation,
                                  mlp_dim=cfg.mlp_dim, embed_dim=cfg.embed_dim, loop_start=cfg.loop_start,
                                  loop_end=cfg.loop_end, num_loops=cfg.num_loops,
                                  logit_softcap=cfg.logit_softcap, embed_skip=cfg.embed_skip, value_residual=cfg.value_residual,
                                  dense_value_residual=cfg.dense_value_residual, free_value_residual=cfg.free_value_residual,
                                  dynamic_value_residual=cfg.dynamic_value_residual,
                                  moe_experts=cfg.moe_experts, moe_top_k=cfg.moe_top_k,
                                  bigram_rows=cfg.bigram_rows, mixer=cfg.mixer, attention_layers=cfg.attention_layers,
                                  parallel_block=cfg.parallel_block,
                                  tokenizer=cfg.tokenizer)
    model = Transformer(model_cfg).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg.name}: {n_params / 1e6:.1f}M parameters")
    optimizers = build_optimizers(model, cfg)
    train_model = torch.compile(model) if cfg.compile else model
    data = MixedSource(cfg.data_dir, cfg.mix, cfg.seed, cfg.align_starts)
    feeder = BatchFeeder(data, cfg)

    def full_ce(hidden, weight, targets):
        logits = hidden @ weight.T
        if model_cfg.logit_softcap > 0:
            logits = model_cfg.logit_softcap * torch.tanh(logits / model_cfg.logit_softcap)
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
    full_loss = torch.compile(full_ce) if cfg.compile_loss else None
    ema = None
    teacher = None
    if cfg.teacher:
        if cfg.sampled_k > 0:
            raise ValueError("Distillation needs the student's full softmax, so it can't use sampled_k")
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(ROOT / cfg.teacher, dtype=torch.bfloat16).cuda().eval()
        teacher.requires_grad_(False)
        if teacher.config.vocab_size > cfg.vocab_size:
            raise ValueError(f"The teacher's vocab ({teacher.config.vocab_size}) is larger than vocab_size")
        print(f"teacher {cfg.teacher}: {sum(p.numel() for p in teacher.parameters()) / 1e6:.0f}M parameters")
        teacher_forward = torch.compile(teacher) if cfg.compile else teacher
        loss_fn = torch.compile(distill_loss) if cfg.compile else distill_loss

    budget_s = cfg.time_budget_min * 60
    step, tokens, train_time = 0, 0, 0.0
    loss_ema = None
    ckpt_path = run_dir / "latest.pt"
    if cfg.resume or cfg.init_from:  # a resumed candidate continues from its own latest.pt, not the shared stop.pt
        if cfg.untie_at > 0:
            raise ValueError("Resuming isn't supported with untie_at")
        ckpt = torch.load(ckpt_path if cfg.resume else cfg.init_from, map_location="cuda")
        if not cfg.resume:
            check_init_from(ckpt.get("config", {}), cfg)
        model.load_state_dict(ckpt["model"])
        for (optimizer, _), state in zip(optimizers, ckpt["optimizers"]):
            optimizer.load_state_dict(state)
        step, tokens, train_time = ckpt["step"], ckpt["tokens"], ckpt["train_time"]
        loss_ema = ckpt["loss_ema"]
        ema = ckpt["ema"]
        data.rng.bit_generator.state = ckpt["data_rng"]
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "cuda_rng" in ckpt:  # older checkpoints didn't save it
            torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu())
        print(f"{'Resumed' if cfg.resume else 'Started from ' + cfg.init_from + ','} at step {step}, {train_time / 60:.1f} min",
              flush=True)
    if cfg.count_startup:  # this process's startup, also after a resume, since the restart takes that long again
        train_time += process_age_s()
    last_ckpt, last_eval = train_time, train_time
    # Touched every 30 seconds while training, so a watchdog can tell a hung run from a slow one
    heartbeat, last_beat = run_dir / "heartbeat", 0.0
    torch.cuda.synchronize()
    def save_state(path: Path):
        # Written to a temporary file first, so a crash mid-save can't destroy the previous checkpoint
        torch.save({"model": model.state_dict(), "optimizers": [o.state_dict() for o, _ in optimizers],
                    "step": step, "tokens": tokens, "train_time": train_time, "loss_ema": loss_ema, "ema": ema,
                    "data_rng": data.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(), "config": asdict(cfg)},
                   path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def budget_used() -> float:
        return tokens / (cfg.token_budget_M * 1e6) if cfg.token_budget_M > 0 else train_time / budget_s
    while budget_used() < 1:
        t0 = time.perf_counter()
        lr_scale = lr_schedule(step, budget_used(), cfg)
        for optimizer, base_lr in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = group.get("base_lr", base_lr) * lr_scale
                if cfg.muon_momentum_start > 0 and "momentum" in group:
                    frac = min(step / 300, 1)
                    group["momentum"] = cfg.muon_momentum_start + (cfg.muon_momentum - cfg.muon_momentum_start) * frac
        progress = budget_used()
        grad_accum = stage_value(cfg.accum_schedule, progress, cfg.grad_accum)
        seq_len = stage_value(cfg.seq_schedule, progress, cfg.seq_len)
        if cfg.mix_schedule:
            data.set_mix(stage_value(cfg.mix_schedule, progress, cfg.mix))
        for _ in range(grad_accum):
            sampled = cfg.sampled_k > 0 and progress < cfg.sampled_until
            inputs, targets, candidates = feeder.get(cfg.batch_size * cfg.seq_len // seq_len, seq_len, sampled)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if sampled:
                    hidden = train_model(inputs, return_hidden=True)
                    if candidates is None:
                        random_ids = torch.randint(0, cfg.vocab_size, (cfg.sampled_k,), device=targets.device)
                        candidates = torch.cat([targets.flatten(), random_ids]).unique()
                        targets = torch.searchsorted(candidates, targets)
                    logits = hidden @ model.vocab_projection.weight[candidates].T
                elif full_loss is not None and teacher is None:
                    hidden = train_model(inputs, return_hidden=True)
                    logits = None
                else:
                    logits = train_model(inputs)
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher_forward(inputs).logits[..., :cfg.vocab_size]
                    loss, ce = loss_fn(logits, teacher_logits, targets, cfg.distill_alpha, cfg.distill_temp)
                elif logits is None:
                    loss = ce = full_loss(hidden, model.vocab_projection.weight, targets)
                else:
                    loss = ce = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
            (loss / grad_accum).backward()
            tokens += inputs.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for optimizer, _ in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        if cfg.untie_at > 0 and progress >= cfg.untie_at and model_cfg.tie_embeddings:
            head = torch.nn.Parameter(model.vocab_projection.weight.detach().clone())
            model.vocab_projection.weight = head
            model_cfg.tie_embeddings = False  # so the saved checkpoint loads with a separate head
            optimizers[0][0].add_param_group({"params": [head], "base_lr": getattr(cfg, "head_lr", 0.0) or cfg.lr})
            train_model = torch.compile(model) if cfg.compile else model
        if cfg.ema_start_frac > 0 and budget_used() >= cfg.ema_start_frac:
            with torch.no_grad():
                if ema is None:
                    ema = {k: p.detach().clone() for k, p in model.named_parameters()}
                else:
                    for k, p in model.named_parameters():
                        ema[k].lerp_(p, 1 - cfg.ema_decay)
        if step % cfg.log_every == 0:
            loss_val = ce.item()  # the cross-entropy part, comparable with and without a teacher; syncs for timing
            loss_ema = loss_val if loss_ema is None else 0.9 * loss_ema + 0.1 * loss_val
            writer.add_scalar("train/loss", loss_val, tokens)
            writer.add_scalar("train/grad_norm", grad_norm.item(), tokens)
            writer.add_scalar("train/cpu_load", os.getloadavg()[0], tokens)  # other jobs on the machine slow data and Python work
        else:
            loss_val = None
        train_time += time.perf_counter() - t0
        if time.time() - last_beat > 30:
            heartbeat.touch()
            last_beat = time.time()
        if loss_val is not None and step % (cfg.log_every * 10) == 0:
            print(f"step {step} | {train_time / 60:.1f}/{cfg.time_budget_min:.0f} min | "
                  f"loss {loss_ema:.4f} | {tokens / train_time:,.0f} tok/s", flush=True)
        if cfg.eval_every_min > 0 and train_time - last_eval >= cfg.eval_every_min * 60:
            last_eval = train_time
            bpb = evaluate_bpb(model, cfg)
            for k, v in bpb.items():
                writer.add_scalar(f"val_bpb/{k}", v, tokens)
            print(f"step {step} | {train_time / 60:.1f} min | {tokens / 1e6:.0f}M tokens | "
                  f"val BPB {bpb['weighted']:.4f}", flush=True)
        if cfg.ckpt_every_min > 0 and train_time - last_ckpt >= cfg.ckpt_every_min * 60:
            last_ckpt = train_time
            save_state(ckpt_path)
        if cfg.stop_at > 0 and budget_used() >= cfg.stop_at:
            save_state(run_dir / "stop.pt")
            print(f"Stopped at {budget_used():.1%} of the budget (step {step}, {tokens / 1e6:.0f}M tokens, "
                  f"{train_time / 60:.1f} min): {run_dir / 'stop.pt'}", flush=True)
            return

    t0 = time.perf_counter()
    torch.cuda.synchronize()  # without per-step syncs the GPU can still be finishing queued steps: count that time
    train_time += time.perf_counter() - t0
    if ema is not None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(ema[k])
    t0 = time.perf_counter()
    bpb = evaluate_bpb(model, cfg)
    eval_time = time.perf_counter() - t0
    result = {
        "name": cfg.name, "val_bpb": bpb, "params_M": round(n_params / 1e6, 1),
        "steps": step, "tokens_M": round(tokens / 1e6, 1),
        "tok_per_s": round(tokens / train_time), "train_min": round(train_time / 60, 1),
        "eval_s": round(eval_time), "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "config": asdict(cfg),
    }
    for k, v in bpb.items():
        writer.add_scalar(f"val_bpb/{k}", v, tokens)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
    with open(ROOT / "results/pretrain.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    torch.save({"model": model.state_dict(), "model_config": asdict(model_cfg), "config": asdict(cfg)},
               run_dir / "final.pt")


if __name__ == "__main__":
    main()
