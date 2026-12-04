"""
RL with verifiable rewards: on-policy policy gradient with group baselines (GRPO-style), on math (GSM8K's training
split), open-domain QA with search (TriviaQA's and NQ's training splits, qa.py), or a mix.

Each step samples `group` replies to each of `problems` training problems, with the tools, at temperature 1 from
the full distribution. A math reply's reward is 1 if it ends with '#### <correct answer>' and 0 otherwise. A QA
reply's is qa.REWARDS: +1 correct, 0 for '#### I don't know' and -1 wrong, so it pays to answer only when the model
is more likely right than wrong. A code output reply (codegen.py) gets 1 for the program's exact output after '####'. A reply
that doesn't end within max_new_tokens gets 0 (math, code) or the wrong-answer reward (QA). A reply's advantage is its reward minus its group's mean, so groups where every reply
scored the same give no signal. The loss
raises the log-probability of the tokens in better-than-average replies and lowers it in worse ones. Only tokens the
model sampled are trained (plus <|im_end|> when it chose to stop); the prompt and calculator results aren't. One
gradient step per batch keeps it on-policy, so there's no importance ratio or clipping.

Held-out problems (GSM8K test and SVAMP for math, TriviaQA and NQ validation for QA) are scored greedily every
eval_every steps, and in full at the end, appended to results/rl.jsonl.

Usage: python rl.py --name=rl-math [--init=../training_runs/sft-math/final.pt] [--any_config_field=value ...]
       python rl.py --name=rl-qa --tasks=math,qa --qa_fraction=0.5   # half of each step's problems are QA
       python rl.py --name=rl-math --resume=true   # continues from training_runs/rl-math/latest.pt
       python rl.py --name=rl-replay-v3 --init=../training_runs/sft-v3/final.pt --replay_data=../data/sft-abstain-v3
           # math RL with the abstention labels (and their chat and TinyGSM replay) trained alongside each step
"""
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from chat import END, GSM8K_DIR, PAD, evaluate_math, extract_number, generate, model_tokenizer, prompt_ids
from model import Transformer, TransformerConfig, cap_gpu_memory
from qa import REWARDS, evaluate_qa, grade, load_questions
from train import build_optimizers, parse_args, process_age_s, stage_value

ROOT = Path(__file__).parent.parent


@dataclass
class RLConfig:
    name: str = "rl"
    init: str = str(ROOT / "training_runs/sft-math/final.pt")
    tasks: str = "math"  # any of "math", "tinygsm", "qa" and "code" (code output prediction, codegen.py), comma-separated
    # "tinygsm": problems from TinyGSM shard 12 (never in SFT), answers from running their solutions, with 3+ steps
    # (prepare_sft.py --rl_pool=1 builds data/math/tinygsm_rl.jsonl), rewarded like GSM8K
    tinygsm_fraction: float = 0.5  # with several tasks, the share of each step's problems from the TinyGSM pool
    # "reading": the reply starts with a search call and results that contain an accepted answer, and the model writes
    # the answer (or abstains). Items: TriviaQA/NQ training questions from relabel-sftv3 whose real BM25 results hold an
    # answer, and as many SQuAD reading items (own paragraph among distractors). Reward 1 correct, 0 abstain,
    # reading_wrong wrong
    reading_fraction: float = 0.25
    reading_wrong: float = -1.0
    qa_fraction: float = 0.5  # with several tasks, the share of each step's problems that are QA
    code_fraction: float = 0.5  # with several tasks, the share of each step's problems that are code output prediction
    # The QA reward for a wrong answer by stage, as [[fraction of steps, reward], ...]. A curriculum such as
    # [[0, 0.0], [0.6, -1.0]] lets the model learn to find answers before wrong ones are penalized; evals always use
    # qa.REWARDS (+1 / 0 / -1)
    qa_wrong_schedule: list = field(default_factory=lambda: [[0, -1.0]])
    steps: int = 300
    problems: int = 16  # training problems per step
    group: int = 16  # replies sampled per problem
    max_new_tokens: int = 320
    temperature: float = 1.0
    lr: float = 2e-5  # AdamW, constant after warmup
    # Weight of a KL penalty toward the initial model on the trained sequences' sampled tokens (GRPO's k3 estimator),
    # which keeps the policy near the SFT model; 0 turns it off
    kl_beta: float = 0.0
    muon_lr: float = 0.0  # 0 puts every parameter on AdamW; Muon's fixed-size updates suit noisy RL gradients poorly
    weight_decay: float = 0.0
    beta2: float = 0.95
    muon_momentum: float = 0.95
    warmup_steps: int = 10
    grad_clip: float = 1.0
    micro_batch: int = 8  # sequences per forward/backward pass
    gen_batch: int = 64  # sequences per generation batch
    eval_every: int = 50
    eval_limit: int = 400  # problems per benchmark in the periodic evals
    final_eval_limit: int = 0  # problems per benchmark in the final eval; 0 scores them all
    resume: bool = False  # continue from training_runs/<name>/latest.pt
    # Steps at which to also save the model as step<N>.pt (final.pt's format, so posteval.py can score it), with the
    # training minutes so far: a shorter run's result without running it again, since the LR is constant after warmup
    save_steps: list = field(default_factory=list)
    seed: int = 1337
    # Supervised replay: each step also trains on replay_rows random rows of a prepare_sft.py set (its train split,
    # loss on assistant tokens), such as the abstention labels with chat and TinyGSM, so RL can't erode what that set
    # teaches. Its gradient is clipped on its own and scaled by replay_weight before it joins the RL gradient
    replay_data: str = ""
    replay_rows: int = 64
    replay_weight: float = 1.0
    replay_micro_batch: int = 2  # replay rows per forward/backward pass (1,025 tokens each, beside the generation cache)
    # Token-level credit from privileged context (RESEARCH.md RL item 6): on GSM8K math replies with negative advantage,
    # a frozen copy of the initial model scores each sampled token with and without the worked solution in the prompt;
    # tokens whose log-prob drops most when it's shown take more of the reply's blame (credit_weights). 0 is plain GRPO
    credit_lambda: float = 0.0
    # Also right replies: their credit moves toward tokens the solution makes more likely (where the student was unsure
    # but right), so a token type blamed in wrong replies is credited in right ones and GRPO's balance holds
    credit_symmetric: bool = False
    # Subtract each token type's typical delta before standardizing: a running mean (decay credit_decay per step) of
    # its delta in right replies, or in all replies for types with fewer than 5 right uses. The teacher's dislike of
    # a token's form (' (' in code, which GSM8K's prose rarely uses) cancels, and only how this reply differs is left
    credit_debias: bool = False
    credit_decay: float = 0.9
    # Center the credit's extra term (token advantage minus its reply's advantage) per token type over the step's
    # trained tokens, so every token type's net push is exactly plain GRPO's and credit only moves blame between
    # occurrences of the same token. Three runs without it collapsed from drift on common tokens (RESULTS.md)
    credit_center: bool = False
    # Control: shuffle delta among each reply's judged tokens, so the multipliers keep their distribution but carry
    # no information about which token is which
    credit_shuffle: bool = False
    # Format guard: stop when Python calls per reply or the share of replies that end stay below these for
    # guard_steps steps in a row (a collapsing run, rl-credit-l1 and rl-credit-nofence-l1); 0 turns it off
    # Monte Carlo line credit (RESULTS.md, planted bugs): for wrong math replies in groups with signal, binary-search
    # the program line where the success rate of mc_k continuations falls below half its value at the program's
    # start, then move mc_alpha of the reply's blame onto that line's tokens (the rest spread evenly; total unchanged).
    # Right replies keep a flat advantage. 0 is plain GRPO
    mc_alpha: float = 0.0
    mc_k: int = 4
    # On-policy distillation toward the model told the answer (RESULTS.md, token-level credit): adds distill_beta times
    # the reverse KL, sum over the vocabulary of p (log p - log q), between the policy p (the question alone) and a
    # frozen copy of the initial model q given privileged context (distill_template), at the chosen positions of each
    # math reply's sampled tokens: "judged" (all, before the final '####'), "numops" (digits and + - * /), "ops"
    # (+ - * / only), or
    # "mc_line" (the line Monte Carlo blames, wrong replies only). 0 turns it off
    distill_beta: float = 0.0
    distill_template: str = "answer"
    distill_positions: str = "judged"
    guard_calls: float = 0.0
    guard_ended: float = 0.0
    guard_steps: int = 3
    # DAPO's dynamic sampling (RESEARCH.md RL item 7): a group whose replies all get the same reward carries no signal
    # (about 40% of groups here). With this on, up to dynamic_rounds more rounds of `problems` problems are generated
    # until the step has `problems` groups with signal (fewer if the rounds run out). Logged reward, length and format
    # stats stay those of the first round, unfiltered, as in a plain run. Single-task runs only
    dynamic_sampling: bool = False
    dynamic_rounds: int = 2
    # Several updates per batch (PPO, DAPO): the step's sequences are split into ppo_minibatches random minibatches
    # and passed over ppo_epochs times, one optimizer step per minibatch, on the clipped surrogate
    # min(r A, clip(r, 1 - clip_low, 1 + clip_high) A), r the token's probability ratio to the policy that sampled it.
    # DAPO's "clip-higher" (clip_high > clip_low) leaves more room to raise unlikely tokens. 1 and 1 is the plain
    # on-policy update (r = 1, the same gradient), and takes the old code path
    # The planted-bug game's detective (RESEARCH.md RL item 8, detect_game.py), with --tasks=math,detect: each step
    # also plays detect_boards boards, built from the right math replies of earlier steps (the last detect_buffer of
    # them), clean with probability detect_clean, else with one planted bug; the model replies with the program, fixed
    # or kept. On top of the `problems` math problems, so math training is the same as a plain run's
    detect_boards: int = 16
    detect_clean: float = 1 / 3
    detect_buffer: int = 4000
    ppo_epochs: int = 1
    ppo_minibatches: int = 1
    clip_low: float = 0.2
    clip_high: float = 0.28


def train_problems() -> list[tuple[str, float]]:
    rows = pq.read_table(GSM8K_DIR / "train-00000-of-00001.parquet").to_pylist()
    return [(r["question"], float(extract_number(r["answer"]))) for r in rows]


def reward(reply_text: str, gold: float) -> float:
    answer = extract_number(reply_text)
    return float(answer is not None and math.isclose(float(answer), gold, abs_tol=1e-4))


def reading_problems(relabel: str = "relabel-sftv3") -> list[tuple[str, dict]]:
    """(question, {"answers", "prefix"}): retrieved items whose search results contain an answer, then SQuAD items."""
    from qa import DEMOS, find_answer
    retrieved = []
    for name in ["triviaqa", "nq"]:
        answers = dict(load_questions(name, "train"))
        with open(DEMOS / f"{relabel}_{name}.jsonl") as f:
            for d in map(json.loads, f):
                prefix = d["reply"].rsplit("#### ", 1)[0]
                if d["question"] in answers and find_answer(prefix, answers[d["question"]]):
                    retrieved.append((d["question"], {"answers": answers[d["question"]], "prefix": prefix}))
    with open(DEMOS / "reading_squad_train.jsonl") as f:
        squad = [(d["question"], {"answers": d["answers"], "prefix": d["prefix"]})
                 for d in map(json.loads, (line for _, line in zip(range(len(retrieved)), f)))]
    print(f"reading: {len(retrieved):,} retrieved items, {len(squad):,} SQuAD items", flush=True)
    return retrieved + squad


def task_problems(task: str) -> list[tuple[str, object]]:
    """(question, answer) pairs: a number for math, a list of accepted answers for QA."""
    if task == "reading":
        return reading_problems()
    if task == "math":
        return train_problems()
    if task == "tinygsm":
        with open(Path(__file__).parent.parent / "data/math/tinygsm_rl.jsonl") as f:
            return [(p["question"], p["answer"]) for p in map(json.loads, f)]
    if task == "code":
        from codegen import load
        return load("train")
    if task == "detect":  # boards come from the run's own right replies
        return []
    return load_questions("triviaqa", "train") + load_questions("nq", "train")


def task_reward(task: str, reply_text: str, answer, qa_wrong: float = REWARDS["wrong"], reading_wrong: float = -1.0) -> float:
    if task == "reading":
        outcome = grade(reply_text, answer["answers"])
        return reading_wrong if outcome == "wrong" else REWARDS[outcome]
    if task in ("math", "tinygsm"):
        return reward(reply_text, answer)
    if task == "code":
        from codegen import reward as code_reward
        return code_reward(reply_text, answer)
    if task == "detect":
        from chat import python_tool
        from detect_game import reward as detect_reward
        return detect_reward(reply_text, answer, python_tool)
    outcome = grade(reply_text, answer)
    return qa_wrong if outcome == "wrong" else REWARDS[outcome]


def task_prompt(tokenizer, task: str, question: str, answer) -> list[int]:
    """The chat prompt, and for reading, the search call and results the reply starts from (tokenized piece by piece,
    as qa.evaluate_reading does; they're in the prompt, so they're never trained on)."""
    from chat import segments
    ids = prompt_ids(tokenizer, [{"role": "user", "content": question}])
    if task == "reading":
        for piece, _ in segments(answer["prefix"]):
            ids += tokenizer.encode(piece).ids if piece else []
    return ids


CREDIT_PROMPT = "{question}\n\nA correct solution, for reference:\n{solution}"  # as credit_study.py
# The same, telling the teacher the reply will be Python, so code's form isn't what it objects to
CODE_PROMPT = ("{question}\n\nA correct solution in words, for reference:\n{solution}\n\n"
               "Solve it by writing a Python function that computes the answer.")


DISTILL_TEMPLATES = {  # privileged context for the distillation teacher: (system message, user message)
    "answer": (None, "{question}\n\nThe correct answer is {answer:g}."),
    "hint": (None, "{question} (Answer: {answer:g})"),
    "check": (None, "{question}\n\nCheck your work: the answer should be {answer:g}."),
    "system": ("The correct answer to the user's problem is {answer:g}.", "{question}"),
    "prose": (None, CREDIT_PROMPT),
    "prose_code": (None, CODE_PROMPT),  # the prose solution, and that the reply will be a Python function
    "placebo": (None, "{question}\n\nThis is a math word problem."),  # control: extra context, no information
}


def teacher_prompt(tokenizer, template: str, question: str, answer: float, solution: str = "") -> list[int]:
    system, user = DISTILL_TEMPLATES[template]
    fields = {"question": question, "answer": answer, "solution": solution}
    messages = ([{"role": "system", "content": system.format(**fields)}] if system else []) + \
        [{"role": "user", "content": user.format(**fields)}]
    return prompt_ids(tokenizer, messages)


def gsm8k_solutions() -> dict[str, str]:
    """Question -> GSM8K's worked solution, calculator annotations removed and '#### 18' as 'The answer is 18.'"""
    rows = pq.read_table(GSM8K_DIR / "train-00000-of-00001.parquet").to_pylist()
    return {r["question"]: re.sub(r"\n#### (.+)$", r"\nThe answer is \1.", re.sub(r"<<[^>]*>>", "", r["answer"]).strip())
            for r in rows}


@torch.no_grad()
def reply_logprobs(model, pairs: list[tuple[list[int], list[int]]], max_tokens: int = 4096) -> list[np.ndarray]:
    """For each (prefix, reply), the model's log-prob of each reply token given the prefix and the reply before it."""
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = [None] * len(pairs)
    b = 0
    while b < len(order):
        width = len(pairs[order[b]][0]) + len(pairs[order[b]][1])
        e = b + 1
        while e < len(order) and (e - b + 1) * (len(pairs[order[e]][0]) + len(pairs[order[e]][1])) <= max_tokens:
            e += 1
        rows = order[b:e]
        width = max(len(pairs[i][0]) + len(pairs[i][1]) for i in rows)
        x = torch.full((len(rows), width), PAD, dtype=torch.long)
        for r, i in enumerate(rows):
            x[r, :len(pairs[i][0]) + len(pairs[i][1])] = torch.tensor(pairs[i][0] + pairs[i][1])
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1])
        logp = -F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(rows), -1)
        for r, i in enumerate(rows):
            start = len(pairs[i][0]) - 1
            out[i] = logp[r, start:start + len(pairs[i][1])].cpu().numpy()
        b = e
    return out


def credit_weights(delta: np.ndarray, keep: np.ndarray, lam: float, right: bool = False) -> np.ndarray:
    """
    Per-token multipliers of a reply's advantage. delta = log q(token | question + solution) - log p(token | question),
    z its standardized value over the judged tokens (keep). A wrong reply's multiplier is 1 - lam * z (tokens the
    solution makes least likely take more blame), a right reply's 1 + lam * z (tokens it makes more likely, where the
    student was unsure but right, take more credit): together, advantage A + lam * |A| * z. Floored at 0 (no token is
    pushed against its reply's outcome) and rescaled to mean 1 over the judged tokens, so the reply's total is
    unchanged. Tokens not judged keep 1.
    """
    factor = np.ones(len(delta))
    d = delta[keep]
    if len(d) < 3 or d.std() < 1e-6:
        return factor
    z = (d - d.mean()) / d.std()
    f = np.maximum(1 + lam * (z if right else -z), 0)
    factor[keep] = f * len(f) / f.sum()
    return factor


def mc_line_credit(model, tokenizer, cfg, batch, prompts, replies, advantages, sequences):
    """
    Monte Carlo line credit (cfg.mc_alpha). Values come from cfg.mc_k continuations sampled from the start of a
    program line, scored by running the completed program; the edited program's own value (after its last line) is
    0 for a wrong reply. With tau half the value at the program's start, a binary search finds adjacent cuts lo, lo+1
    with value(lo) >= tau > value(lo+1), in about 1 + log2(lines) batched rounds; line lo takes mc_alpha of the
    reply's blame. Replies whose program-start value is 0 (every continuation fails) keep a flat advantage.
    """
    from mc_credit_study import line_cuts, program_right
    signal = [(s_i, i) for s_i, i in enumerate(i for i, a in enumerate(advantages) if a != 0)]
    cands = []
    for s_i, i in signal:
        task, _, answer = batch[i // cfg.group]
        if advantages[i] < 0 and task in ("math", "tinygsm"):
            cuts = line_cuts(tokenizer, replies[i]["tokens"])
            if len(cuts) >= 3:
                cands.append({"s_i": s_i, "i": i, "gold": answer, "cuts": cuts, "lo": 0, "hi": len(cuts) - 1,
                              "values": {len(cuts) - 1: 0.0}})

    def measure(requests):
        prompts_k = [prompts[c["i"]] + replies[c["i"]]["tokens"][:c["cuts"][j]] for c, j in requests for _ in range(cfg.mc_k)]
        if not prompts_k:
            return
        # Padded to whole batches: generate keeps a full-context KV cache and graphs for every batch size it sees, so
        # a new remainder each step piled up caches until training ran out of memory (rl-mc-a05, step 44)
        n_real = len(prompts_k)
        prompts_k += [prompts_k[0]] * (-n_real % cfg.gen_batch)
        outs = generate(model, prompts_k, 200, temperature=cfg.temperature, top_k=0, batch_size=cfg.gen_batch,
                        tokenizer=tokenizer, details=True)[:n_real]
        for n, (c, j) in enumerate(requests):
            prefix = replies[c["i"]]["tokens"][:c["cuts"][j]]
            c["values"][j] = float(np.mean([program_right(tokenizer.decode(prefix + outs[n * cfg.mc_k + r]["tokens"]),
                                                          c["gold"]) for r in range(cfg.mc_k)]))

    measure([(c, 0) for c in cands])
    live = [c for c in cands if c["values"][0] > 0]
    rollouts = len(cands) * cfg.mc_k
    while True:
        open_ = [c for c in live if c["hi"] - c["lo"] > 1]
        if not open_:
            break
        requests = [(c, (c["lo"] + c["hi"]) // 2) for c in open_]
        measure(requests)
        rollouts += len(requests) * cfg.mc_k
        for c, mid in requests:
            if c["values"][mid] >= c["values"][0] / 2:
                c["lo"] = mid
            else:
                c["hi"] = mid
    blamed_lines, spans = [], {}
    for c in live:
        i, tokens, cuts = c["i"], replies[c["i"]]["tokens"], c["cuts"]
        cut = len(tokens)
        for j in range(len(tokens) - 1, -1, -1):
            if "####" in tokenizer.decode(tokens[j:]):
                cut = j
                break
        judged = np.array([j < cut and bool(replies[i]["sampled"][j]) for j in range(len(tokens))])
        line = np.zeros(len(tokens), bool)
        line[cuts[c["lo"]]:cuts[c["lo"] + 1]] = True
        line &= judged
        if not line.any():
            continue
        factor = np.ones(len(tokens))
        factor[judged] = (1 - cfg.mc_alpha) + cfg.mc_alpha * line[judged] * judged.sum() / line.sum()
        ids, trained, advantage = sequences[c["s_i"]]
        per_id = [advantage] * len(ids)
        for j, f in enumerate(factor):
            per_id[len(prompts[i]) + j] = advantage * f
        sequences[c["s_i"]] = (ids, trained, per_id)
        blamed_lines.append(c["lo"] / (len(cuts) - 1))
        spans[c["s_i"]] = (cuts[c["lo"]], cuts[c["lo"] + 1])
    stats = {"replies": len(cands), "blamed": len(blamed_lines), "rollouts": rollouts,
             "start_value": float(np.mean([c["values"][0] for c in cands])) if cands else 0.0,
             "blamed_position": float(np.mean(blamed_lines)) if blamed_lines else 0.0}
    return sequences, stats, spans


def policy_loss(model, batch: list[tuple[list[int], list[int], float]], n_tokens: int, reference=None,
                kl_beta: float = 0.0, distill: dict | None = None, distill_beta: float = 0.0, old: dict | None = None,
                clip_low: float = 0.2, clip_high: float = 0.28):
    """
    batch holds (token ids, trained flags per id, advantage: one per sequence, or one per id). Returns the summed advantage-weighted negative
    log-probability of the trained tokens, divided by n_tokens (the trained tokens in the whole step). With a
    reference model and kl_beta > 0, adds kl_beta times the k3 estimate of KL(policy || reference) on those tokens:
    exp(r) - r - 1 with r = log p_ref - log p, which is never negative and is 0 where the two agree.
    With old (id(ids) -> the sampling policy's log-probs of ids[1:], sequence_logprobs), the advantage term is the
    clipped surrogate min(r A, clip(r, 1 - clip_low, 1 + clip_high) A) with r = exp(log p - log p_old) instead.
    Returns (loss, distilled KL sum, (tokens where the clip binds, tokens with nonzero weight)).
    """
    width = max(len(ids) for ids, _, _ in batch)
    x = torch.full((len(batch), width), PAD, dtype=torch.long)
    weight = torch.zeros((len(batch), width))
    for r, (ids, trained, advantage) in enumerate(batch):
        x[r, :len(ids)] = torch.tensor(ids)
        weight[r, :len(ids)] = torch.tensor(trained, dtype=torch.float32) * torch.as_tensor(advantage, dtype=torch.float32)
    x, weight = x.cuda(), weight.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x[:, :-1])
    logp = -F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
    w = weight[:, 1:].flatten()
    clip_stats = (0, 0)
    if old is None:
        loss = -(logp * w).sum() / n_tokens
    else:
        o = torch.zeros((len(batch), width - 1))
        for r, (ids, _, _) in enumerate(batch):
            o[r, :len(ids) - 1] = old[id(ids)]
        ratio = torch.exp(logp - o.cuda().flatten())
        clipped = ratio.clamp(1 - clip_low, 1 + clip_high)
        loss = -torch.minimum(ratio * w, clipped * w).sum() / n_tokens
        active = w != 0
        clip_stats = (int(((clipped * w < ratio * w) & active).sum().item()), int(active.sum().item()))
    if reference is not None and kl_beta > 0:
        trained = torch.zeros_like(weight)
        for r, (ids, flags, _) in enumerate(batch):
            trained[r, :len(ids)] = torch.tensor(flags, dtype=torch.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_logits = reference(x[:, :-1])
        ref_logp = -F.cross_entropy(ref_logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
        log_ratio = ref_logp - logp
        kl = torch.exp(log_ratio) - log_ratio - 1
        loss = loss + kl_beta * (kl * trained[:, 1:].cuda().flatten()).sum() / n_tokens
    distill_sum = 0.0
    rows = [(r, distill[id(ids)]) for r, (ids, _, _) in enumerate(batch) if distill and id(ids) in distill]
    if rows and distill_beta > 0:
        # distill[id(ids)] = (teacher prefix ids, prompt length, positions t in ids whose token is distilled). The
        # policy's distribution for token t is its logits at t - 1; the teacher's, on teacher prefix + reply, at
        # len(prefix) + (t - prompt length) - 1
        twidth = max(len(tp) + len(batch[r][0]) - plen for r, (tp, plen, _) in rows)
        tx = torch.full((len(rows), twidth), PAD, dtype=torch.long)
        for n, (r, (tp, plen, _)) in enumerate(rows):
            seq = tp + batch[r][0][plen:]
            tx[n, :len(seq)] = torch.tensor(seq)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_logits = reference(tx[:, :-1].cuda())
        s_rows, s_pos, t_rows, t_pos = [], [], [], []
        for n, (r, (tp, plen, positions)) in enumerate(rows):
            for t in positions:
                s_rows.append(r); s_pos.append(t - 1)
                t_rows.append(n); t_pos.append(len(tp) + t - plen - 1)
        if s_rows:
            log_p = F.log_softmax(logits[s_rows, s_pos].float(), -1)
            log_q = F.log_softmax(t_logits[t_rows, t_pos].float(), -1)
            kl = (log_p.exp() * (log_p - log_q)).sum(-1)
            loss = loss + distill_beta * kl.sum() / n_tokens
            distill_sum = kl.sum().item()
    return loss, distill_sum, clip_stats


@torch.no_grad()
def sequence_logprobs(model, micro_batches: list[list[tuple]]) -> dict:
    """id(ids) -> log-probs of ids[1:] under the model as it is (the sampling policy, before any update), on the CPU."""
    out = {}
    for micro in micro_batches:
        width = max(len(ids) for ids, _, _ in micro)
        x = torch.full((len(micro), width), PAD, dtype=torch.long)
        for r, (ids, _, _) in enumerate(micro):
            x[r, :len(ids)] = torch.tensor(ids)
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1])
        logp = -F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(micro), -1)
        for r, (ids, _, _) in enumerate(micro):
            out[id(ids)] = logp[r, :len(ids) - 1].cpu()
    return out


def main():
    cfg = parse_args(RLConfig)
    cap_gpu_memory()
    run_dir = ROOT / "training_runs" / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir))
    ckpt = torch.load(cfg.init, map_location="cuda")
    model_cfg = TransformerConfig(**{k: v for k, v in ckpt["model_config"].items() if k != "head_dim"})
    model = Transformer(model_cfg).cuda()
    model.load_state_dict(ckpt["model"])
    tokenizer = model_tokenizer(model)
    print(f"{cfg.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters from {cfg.init}")
    optimizers = build_optimizers(model, cfg)
    reference = None
    if cfg.kl_beta > 0 or cfg.credit_lambda > 0 or cfg.distill_beta > 0:  # a frozen copy of the initial model
        reference = Transformer(model_cfg).cuda()
        reference.load_state_dict(ckpt["model"])
        reference.eval().requires_grad_(False)

    tasks = cfg.tasks.split(",")
    if cfg.dynamic_sampling and len(tasks) > 1:
        raise ValueError("dynamic_sampling supports single-task runs only")
    if cfg.ppo_epochs * cfg.ppo_minibatches > 1 and cfg.replay_data:
        raise ValueError("several updates per batch don't combine with replay_data")
    solutions = gsm8k_solutions() if cfg.credit_lambda > 0 or cfg.distill_beta > 0 else {}
    # Running per-token sums for credit_debias: delta and count, in right replies and in all replies
    debias = np.zeros((4, model_cfg.vocab_size))
    shuffle_rng = np.random.default_rng([cfg.seed, 7])
    # With several tasks, QA, code and TinyGSM take their fractions of each step's problems and the first task the rest
    per_step = {tasks[0]: cfg.problems}
    if len(tasks) > 1:
        for task, fraction in [("qa", cfg.qa_fraction), ("code", cfg.code_fraction), ("tinygsm", cfg.tinygsm_fraction),
                               ("reading", cfg.reading_fraction)]:
            if task in tasks and task != tasks[0]:
                per_step[task] = round(cfg.problems * fraction)
        per_step[tasks[0]] = cfg.problems - sum(v for k, v in per_step.items() if k != tasks[0])
    if "detect" in tasks:
        per_step["detect"] = cfg.detect_boards
    pools, orders = {}, {}
    rng = np.random.default_rng(cfg.seed)
    board_buffer, board_rng = deque(maxlen=cfg.detect_buffer), random.Random(cfg.seed + 3)
    for task in tasks:
        if task == "detect":
            continue
        pools[task] = task_problems(task)
        epochs = math.ceil(cfg.steps * per_step[task] / len(pools[task]))
        orders[task] = np.concatenate([rng.permutation(len(pools[task])) for _ in range(epochs)])
        print(f"{task}: {len(pools[task]):,} training problems, {per_step[task]} per step "
              f"({cfg.steps * per_step[task] / len(pools[task]):.2f} epochs)", flush=True)

    # Dynamic sampling's extra problems: their own shuffled stream of the first task's pool
    extra_order = np.random.default_rng([cfg.seed, 5]).permutation(len(pools[tasks[0]]))
    extra_cursor = 0

    replay = None
    if cfg.replay_data:
        replay = (np.load(Path(cfg.replay_data) / "train_ids.npy", mmap_mode="r"),
                  np.load(Path(cfg.replay_data) / "train_mask.npy", mmap_mode="r"))
        print(f"replay: {len(replay[0]):,} rows from {cfg.replay_data}, {cfg.replay_rows} per step "
              f"({cfg.steps * cfg.replay_rows / len(replay[0]):.2f} epochs), weight {cfg.replay_weight}", flush=True)

    def replay_loss(step: int) -> float:
        """Adds the replay rows' gradient (masked next-token loss, mean per assistant token) to the parameters'."""
        rows = np.sort(np.random.default_rng([cfg.seed, step]).choice(len(replay[0]), cfg.replay_rows, replace=False))
        ids = torch.from_numpy(replay[0][rows].astype(np.int64))
        mask = torch.from_numpy(replay[1][rows, 1:].astype(np.float32))
        n = mask.sum().item()
        total = 0.0
        for b in range(0, cfg.replay_rows, cfg.replay_micro_batch):
            x, m = ids[b:b + cfg.replay_micro_batch].cuda(), mask[b:b + cfg.replay_micro_batch].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1])
            loss = (F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none")
                    * m.flatten()).sum() / n
            loss.backward()
            total += loss.item()
        return total

    def evaluate(step: int, limit: int) -> dict:
        model.eval()
        scores = {}
        if "math" in tasks:
            for benchmark in ["gsm8k", "svamp"]:
                result = evaluate_math(model, tokenizer, benchmark, limit=limit)
                scores[benchmark] = {k: v for k, v in result.items() if k != "examples"}
                writer.add_scalar(f"eval/{benchmark}", result["accuracy"], step)
        if "code" in tasks:
            from codegen import evaluate_output
            result = evaluate_output(model, tokenizer, limit=limit)
            scores["code_output"] = {k: v for k, v in result.items() if k != "examples"}
            writer.add_scalar("eval/code_output", result["accuracy"], step)
        if "reading" in tasks:
            from qa import evaluate_reading
            for which in ["squad", "retrieved"]:
                result = evaluate_reading(model, tokenizer, which, limit=limit or (2000 if which == "squad" else 1000))
                result["score"] = round(result["correct"] - result["wrong"], 4)
                scores[f"reading_{which}"] = {k: v for k, v in result.items() if k != "examples"}
                writer.add_scalar(f"eval/reading_{which}", result["score"], step)
        if "qa" in tasks or replay is not None:  # replay of abstention labels: watch whether RL erodes it
            for benchmark in ["triviaqa", "nq"]:
                # limit 0 (the final eval): the first 2,000 TriviaQA questions and all of NQ, as posteval.py
                result = evaluate_qa(model, tokenizer, benchmark, limit=limit or (2000 if benchmark == "triviaqa" else 0))
                scores[benchmark] = {k: v for k, v in result.items() if k != "examples"}
                writer.add_scalar(f"eval/{benchmark}", result["score"], step)
        print(f"step {step} | eval (first {limit or 'all'}) | " + " | ".join(
            f"{b} {s['accuracy']:.2%} (formatted {s['formatted']:.0%})" if "accuracy" in s else
            f"{b} score {s['score']:+.3f} (correct {s['correct']:.1%}, abstain {s['abstain']:.1%}, wrong {s['wrong']:.1%})"
            for b, s in scores.items()), flush=True)
        return scores

    ckpt_path = run_dir / "latest.pt"
    startup_s = process_age_s()  # imports, model and data loading count; the step-0 eval below doesn't
    start_step, prior_s, history = 0, 0.0, []
    if cfg.resume:
        state = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(state["model"])
        for (optimizer, _), opt_state in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(opt_state)
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())  # map_location put it on the GPU
        start_step, prior_s, history = state["step"], state["train_s"], state["history"]
        print(f"Resumed from step {start_step}, {prior_s / 60:.1f} min", flush=True)
    else:
        torch.manual_seed(cfg.seed)
        history.append({"step": 0, **evaluate(0, cfg.eval_limit)})

    heartbeat = run_dir / "heartbeat"
    low_streak, stopped_at = 0, None
    t_start = time.perf_counter() - prior_s - startup_s
    for step in range(start_step, cfg.steps):
        heartbeat.touch()
        lr_scale = min(1.0, (step + 1) / cfg.warmup_steps)
        for optimizer, base_lr in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = base_lr * lr_scale
        t0 = time.perf_counter()
        batch = [(task, *pools[task][i]) for task in tasks if task != "detect"
                 for i in orders[task][step * per_step[task]:(step + 1) * per_step[task]]]
        if "detect" in tasks:
            from detect_game import make_board
            tries = 0
            while sum(b[0] == "detect" for b in batch) < cfg.detect_boards and board_buffer and tries < 10 * cfg.detect_boards:
                tries += 1
                board = make_board(*board_rng.choice(board_buffer), board_rng, cfg.detect_clean)
                if board:
                    batch.append(("detect", *board))
        qa_wrong = stage_value(cfg.qa_wrong_schedule, step / cfg.steps, REWARDS["wrong"])
        # A reply that never ends (runs to max_new_tokens) gets its task's lowest reward whatever it contains:
        # otherwise only the first answer is graded and nothing stops the model from rambling on after it (rl-v3)
        lowest = {"qa": qa_wrong, "reading": cfg.reading_wrong}

        def rollout(problems):
            prompts = [task_prompt(tokenizer, task, q, a) for task, q, a in problems for _ in range(cfg.group)]
            model.eval()
            replies = generate(model, prompts, cfg.max_new_tokens, temperature=cfg.temperature, top_k=0,
                               batch_size=cfg.gen_batch, tokenizer=tokenizer, details=True)
            rewards = torch.tensor([task_reward(problems[i // cfg.group][0], tokenizer.decode(r["tokens"]),
                                                problems[i // cfg.group][2], qa_wrong, cfg.reading_wrong) if r["ended"]
                                    else lowest.get(problems[i // cfg.group][0], 0.0)
                                    for i, r in enumerate(replies)]).view(len(problems), cfg.group)
            return prompts, replies, rewards

        prompts, replies, rewards = rollout(batch)
        first_round = (batch, replies, rewards)  # what a plain run would log
        if "detect" in tasks:  # this step's right math replies become later boards
            for i, r in enumerate(replies):
                task, question, answer = batch[i // cfg.group]
                if task == "math" and r["ended"] and rewards[i // cfg.group, i % cfg.group] == 1:
                    board_buffer.append((question, answer, tokenizer.decode(r["tokens"])))
        dyn_rounds, dyn_generated = 0, len(batch)
        if cfg.dynamic_sampling:
            pick = [b for b in range(len(batch)) if rewards[b].std() > 0]
            while len(pick) < cfg.problems and dyn_rounds < cfg.dynamic_rounds:
                dyn_rounds += 1
                extra = [(tasks[0], *pools[tasks[0]][extra_order[(extra_cursor + k) % len(extra_order)]])
                         for k in range(cfg.problems)]
                extra_cursor += cfg.problems
                p2, r2, w2 = rollout(extra)
                pick += [len(batch) + b for b in range(len(extra)) if w2[b].std() > 0]
                batch, prompts, replies = batch + extra, prompts + p2, replies + r2
                rewards = torch.cat([rewards, w2])
                dyn_generated += len(extra)
            pick = pick[:cfg.problems]
            batch = [batch[b] for b in pick]
            prompts = [prompts[b * cfg.group + j] for b in pick for j in range(cfg.group)]
            replies = [replies[b * cfg.group + j] for b in pick for j in range(cfg.group)]
            rewards = rewards[pick]
            writer.add_scalar("train/dynamic_rounds", dyn_rounds, step + 1)
            writer.add_scalar("train/dynamic_generated", dyn_generated, step + 1)
            writer.add_scalar("train/dynamic_kept", len(pick), step + 1)
        t_gen = time.perf_counter() - t0
        advantages = (rewards - rewards.mean(1, keepdim=True)).flatten().tolist()
        sequences = []
        for prompt, reply, advantage in zip(prompts, replies, advantages):
            if advantage == 0:
                continue
            ids = prompt + reply["tokens"] + [END] * reply["ended"]
            trained = [0] * len(prompt) + reply["sampled"] + [1] * reply["ended"]
            sequences.append((ids, trained, advantage))
        credit_s, blamed = 0.0, []
        if cfg.credit_lambda > 0:
            t1 = time.perf_counter()
            # Wrong math replies (and right ones with credit_symmetric), judged on the tokens the model sampled before
            # the final '####'
            wrong, plain_adv = [], {}
            for s_i, (i, advantage) in enumerate((i, a) for i, a in enumerate(advantages) if a != 0):
                task, question, _ = batch[i // cfg.group]
                if (advantage < 0 or cfg.credit_symmetric) and task == "math" and question in solutions:
                    tokens = replies[i]["tokens"]
                    cut = len(tokens)
                    for j in range(len(tokens) - 1, -1, -1):
                        if "####" in tokenizer.decode(tokens[j:]):
                            cut = j
                            break
                    # Tool syntax isn't judged: shown a prose solution, the teacher finds opening a code block unlikely
                    # in every reply, and blaming it taught the model to stop using the tool (rl-credit-l1)
                    keep = np.array([j < cut and bool(replies[i]["sampled"][j]) and not any(
                        m in tokenizer.decode([tokens[j]]) for m in ("```", "<<")) for j in range(len(tokens))])
                    teacher = prompt_ids(tokenizer, [{"role": "user", "content": CREDIT_PROMPT.format(
                        question=question, solution=solutions[question])}])
                    wrong.append((s_i, i, tokens, keep, teacher))
            if wrong:
                student_lp = reply_logprobs(reference, [(prompts[i], tokens) for _, i, tokens, _, _ in wrong])
                teacher_lp = reply_logprobs(reference, [(teacher, tokens) for _, _, tokens, _, teacher in wrong])
                base = None
                if cfg.credit_debias:  # this step's replies count toward the baseline they're corrected by
                    debias *= cfg.credit_decay
                    for (s_i, i, tokens, _, _), p, q in zip(wrong, student_lp, teacher_lp):
                        sampled = np.array(replies[i]["sampled"], bool)
                        t, d = np.array(tokens)[sampled], (q - p)[sampled]
                        np.add.at(debias[2], t, d)
                        np.add.at(debias[3], t, 1)
                        if sequences[s_i][2] > 0:
                            np.add.at(debias[0], t, d)
                            np.add.at(debias[1], t, 1)
                    base = np.where(debias[1] >= 5, debias[0] / np.maximum(debias[1], 1e-9),
                                    np.where(debias[3] >= 5, debias[2] / np.maximum(debias[3], 1e-9), 0.0))
                for (s_i, i, tokens, keep, _), p, q in zip(wrong, student_lp, teacher_lp):
                    ids, trained, advantage = sequences[s_i]
                    delta = q - p if base is None else q - p - base[np.array(tokens)]
                    if cfg.credit_shuffle:
                        delta = delta.copy()
                        delta[keep] = shuffle_rng.permutation(delta[keep])
                    factor = credit_weights(delta, keep, cfg.credit_lambda, right=advantage > 0)
                    per_id = [advantage] * len(ids)
                    for j, f in enumerate(factor):
                        per_id[len(prompts[i]) + j] = advantage * f
                    sequences[s_i] = (ids, trained, per_id)
                    plain_adv[s_i] = advantage
                    if keep.sum() >= 3:
                        blamed.append(float(factor[keep].max()))
            if cfg.credit_center:
                extra_sum, n_uses = np.zeros(model_cfg.vocab_size), np.zeros(model_cfg.vocab_size)
                for s_i, (ids, trained, advantage) in enumerate(sequences):
                    flags = np.array(trained, bool)
                    tok_ids = np.array(ids)[flags]
                    np.add.at(n_uses, tok_ids, 1)
                    if isinstance(advantage, list):
                        np.add.at(extra_sum, tok_ids, np.array(advantage)[flags] - plain_adv[s_i])
                mean_extra = extra_sum / np.maximum(n_uses, 1)
                for s_i, (ids, trained, advantage) in enumerate(sequences):
                    if isinstance(advantage, list):
                        centered = [a - mean_extra[x] if f else a for a, x, f in zip(advantage, ids, trained)]
                    else:
                        centered = [advantage - mean_extra[x] if f else advantage for x, f in zip(ids, trained)]
                    sequences[s_i] = (ids, trained, centered)
            credit_s = time.perf_counter() - t1
            writer.add_scalar("train/credit_replies", len(wrong), step + 1)
            writer.add_scalar("train/credit_s", credit_s, step + 1)
            if blamed:
                writer.add_scalar("train/credit_max_factor", float(np.mean(blamed)), step + 1)
        mc_s, mc_stats = 0.0, None
        mc_spans = {}
        if cfg.mc_alpha > 0 or (cfg.distill_beta > 0 and cfg.distill_positions == "mc_line"):
            t1 = time.perf_counter()
            sequences, mc_stats, mc_spans = mc_line_credit(model, tokenizer, cfg, batch, prompts, replies, advantages, sequences)
            mc_s = time.perf_counter() - t1
            writer.add_scalar("train/mc_s", mc_s, step + 1)
            for key, v in mc_stats.items():
                writer.add_scalar(f"train/mc_{key}", v, step + 1)

        distill_info = {}  # id(ids) -> (teacher prefix, prompt length, distilled positions in ids)
        if cfg.distill_beta > 0:
            NUMOPS = {" +", " -", " *", " /", "+", "-", "*", "/"}
            for s_i, i in enumerate(i for i, a in enumerate(advantages) if a != 0):
                task, question, answer = batch[i // cfg.group]
                if task not in ("math", "tinygsm"):
                    continue
                tokens = replies[i]["tokens"]
                cut = len(tokens)
                for j in range(len(tokens) - 1, -1, -1):
                    if "####" in tokenizer.decode(tokens[j:]):
                        cut = j
                        break
                pieces = [tokenizer.decode([x]) for x in tokens]
                picked = [j for j in range(cut) if replies[i]["sampled"][j]
                          and not any(m in pieces[j] for m in ("```", "<<"))]
                if cfg.distill_positions == "numops":
                    picked = [j for j in picked if pieces[j].strip().isdigit() or pieces[j] in NUMOPS]
                elif cfg.distill_positions == "ops":
                    picked = [j for j in picked if pieces[j] in NUMOPS]
                elif cfg.distill_positions == "mc_line":
                    span = mc_spans.get(s_i)
                    picked = [j for j in picked if span and span[0] <= j < span[1]]
                if not picked:
                    continue
                if cfg.distill_template == "prose" and question not in solutions:
                    continue
                tp = teacher_prompt(tokenizer, cfg.distill_template, question, float(answer), solutions.get(question, ""))
                ids = sequences[s_i][0]
                distill_info[id(ids)] = (tp, len(prompts[i]), [len(prompts[i]) + j for j in picked])

        model.train()
        n_tokens = sum(sum(trained) for _, trained, _ in sequences)
        loss_sum = 0.0
        # Micro-batches of at most micro_batch rows and micro_batch * 512 padded tokens, so a step of long sequences
        # (code prompts plus long replies) splits into more passes instead of running out of memory
        def micro_batches(seqs):
            out = []
            for seq in sorted(seqs, key=lambda s: len(s[0])):
                if out and len(out[-1]) < cfg.micro_batch and (len(out[-1]) + 1) * len(seq[0]) <= cfg.micro_batch * 512:
                    out[-1].append(seq)
                else:
                    out.append([seq])
            return out

        batches = micro_batches(sequences)
        distill_kl, distill_n = 0.0, sum(len(v[2]) for v in distill_info.values())
        n_updates = cfg.ppo_epochs * cfg.ppo_minibatches
        replay_sum = None
        if n_updates > 1:
            # Several optimizer steps on this batch, each on a random minibatch, against the sampling policy's log-probs
            old = sequence_logprobs(model, batches) if sequences else {}
            order_rng = np.random.default_rng([cfg.seed, step, 11])
            norms, clip_n, clip_total = [], 0, 0
            for _ in range(cfg.ppo_epochs):
                for part in np.array_split(order_rng.permutation(len(sequences)), cfg.ppo_minibatches):
                    mb = [sequences[k] for k in part]
                    mb_tokens = sum(sum(trained) for _, trained, _ in mb)
                    if not mb_tokens:
                        continue
                    for micro in micro_batches(mb):
                        loss, kl_part, (c, t) = policy_loss(model, micro, mb_tokens, reference, cfg.kl_beta,
                                                            distill_info, cfg.distill_beta, old, cfg.clip_low, cfg.clip_high)
                        loss.backward()
                        loss_sum += loss.item() / n_updates
                        distill_kl += kl_part / cfg.ppo_epochs
                        clip_n, clip_total = clip_n + c, clip_total + t
                    norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                    for optimizer, _ in optimizers:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            rl_norm = float(np.mean(norms)) if norms else 0.0
            writer.add_scalar("train/clip_frac", clip_n / max(clip_total, 1), step + 1)
        else:
            for micro in batches:
                loss, kl_part, _ = policy_loss(model, micro, n_tokens, reference, cfg.kl_beta, distill_info, cfg.distill_beta)
                loss.backward()
                loss_sum += loss.item()
                distill_kl += kl_part
            rl_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item() if sequences else 0.0
        if distill_n:
            writer.add_scalar("train/distill_kl", distill_kl / distill_n, step + 1)
            writer.add_scalar("train/distill_positions", distill_n, step + 1)
        if replay is not None:
            # Clipped separately, so a large supervised gradient can't shrink the RL update through a shared clip
            rl_grads = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
            for optimizer, _ in optimizers:
                optimizer.zero_grad(set_to_none=True)
            replay_sum = replay_loss(step)
            # Norms before clipping: with Adam, only the replay's size relative to the RL gradient matters, so these
            # show what replay_weight really does (when the replay's clipped norm dwarfs the RL's, halving it changes little)
            replay_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            writer.add_scalar("train/replay_grad_norm", replay_norm, step + 1)
            for p, g in zip(model.parameters(), rl_grads):
                if p.grad is not None:
                    p.grad.mul_(cfg.replay_weight)
                    if g is not None:
                        p.grad.add_(g)
                elif g is not None:
                    p.grad = g
            writer.add_scalar("train/replay_loss", replay_sum, step + 1)
        writer.add_scalar("train/rl_grad_norm", rl_norm, step + 1)
        if n_updates == 1 and (sequences or replay is not None):
            for optimizer, _ in optimizers:
                optimizer.step()
        for optimizer, _ in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if cfg.dynamic_sampling:  # log the first round, unfiltered, as a plain run would
            batch, replies, rewards = first_round

        task_rewards = " ".join(f"{task} {rewards[[i for i, b in enumerate(batch) if b[0] == task]].mean().item():+.3f}"
                                for task in tasks)
        if "qa" in tasks:
            outcomes = [grade(tokenizer.decode(r["tokens"]), batch[i // cfg.group][2]) for i, r in enumerate(replies)
                        if batch[i // cfg.group][0] == "qa"]
            task_rewards += (f" (correct {outcomes.count('correct') / len(outcomes):.0%} abstain "
                             f"{outcomes.count('abstain') / len(outcomes):.0%} wrong {outcomes.count('wrong') / len(outcomes):.0%},"
                             f" wrong reward {qa_wrong:+g})")
        mean_reward = rewards.mean().item()
        signal = int((rewards.std(1) > 0).sum())
        lengths = [len(r["tokens"]) for r in replies]
        # Format stats (and the guard) on the first task's replies: detect replies answer with a program, not a tool call
        main_replies = [r for i, r in enumerate(replies) if batch[i // cfg.group][0] == tasks[0]]
        calls = sum(tokenizer.decode(r["tokens"]).count("<<") + tokenizer.decode(r["tokens"]).count("\n>>> ")
                    for r in main_replies) / len(main_replies)
        # Shortcut watch for distillation from a teacher told the answer: math replies whose program assigns a literal
        # number found in neither the question nor an earlier line (a hard-coded result instead of a computed one)
        from credit_study import numbers as text_numbers
        consts = []
        for i, r in enumerate(replies):
            task, question, _ = batch[i // cfg.group]
            if task not in ("math", "tinygsm"):
                continue
            seen, hard = text_numbers(question), False
            for line in tokenizer.decode(r["tokens"]).split("####")[0].split("\n"):
                lit = re.fullmatch(r"\s*\w+\s*=\s*(-?\d[\d,]*\.?\d*)\s*", line)
                if lit and text_numbers(lit.group(1)) - seen:
                    hard = True
                seen |= text_numbers(line)
            consts.append(hard)
        if consts:
            writer.add_scalar("train/hardcoded_share", float(np.mean(consts)), step + 1)
        writer.add_scalar("train/reward", mean_reward, step + 1)
        writer.add_scalar("train/groups_with_signal", signal, step + 1)
        writer.add_scalar("train/reply_tokens", sum(lengths) / len(lengths), step + 1)
        # 1-minute load average: other jobs on the machine slow generation, the Python tool and the step time
        writer.add_scalar("train/cpu_load", os.getloadavg()[0], step + 1)
        print(f"step {step + 1}/{cfg.steps} | reward {task_rewards} | groups with signal {signal}/{cfg.problems} | "
              f"tokens {sum(lengths) / len(lengths):.0f} | calls {calls:.1f} | ended {sum(r['ended'] for r in main_replies) / len(main_replies):.0%} | "
              f"loss {loss_sum:+.4f} | " + (f"dynamic {dyn_generated} problems in {dyn_rounds + 1} rounds | " if cfg.dynamic_sampling else "")
              + (f"clip {clip_n / max(clip_total, 1):.1%} | " if n_updates > 1 else "") + (f"mc {mc_stats['blamed']}/{mc_stats['replies']} blamed, {mc_stats['rollouts']} rollouts ({mc_s:.0f}s) | " if mc_stats else "") + (f"credit {len(blamed)} replies, max x{np.mean(blamed):.1f} ({credit_s:.0f}s) | " if blamed else "") + f"grad norm {rl_norm:.3f} | " + (f"replay {replay_sum:.3f} (grad norm {replay_norm:.3f}) | " if replay_sum is not None else "") + f"gen {t_gen:.0f}s train {time.perf_counter() - t0 - t_gen:.0f}s | "
              f"{(time.perf_counter() - t_start) / 60:.1f} min", flush=True)

        ended_share = sum(r["ended"] for r in main_replies) / len(main_replies)
        low = (cfg.guard_calls > 0 and calls < cfg.guard_calls) or (cfg.guard_ended > 0 and ended_share < cfg.guard_ended)
        low_streak = low_streak + 1 if low else 0
        if low_streak >= cfg.guard_steps:
            stopped_at = step + 1
            print(f"Format guard: calls {calls:.2f} / ended {ended_share:.0%} below {cfg.guard_calls} / "
                  f"{cfg.guard_ended:.0%} for {cfg.guard_steps} steps, stopping at step {stopped_at}", flush=True)
            break
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            history.append({"step": step + 1, **evaluate(step + 1, cfg.eval_limit)})
            state = {"model": model.state_dict(), "optimizers": [o.state_dict() for o, _ in optimizers],
                     "cuda_rng": torch.cuda.get_rng_state(), "step": step + 1,
                     "train_s": time.perf_counter() - t_start, "history": history}
            torch.save(state, ckpt_path.with_suffix(".tmp"))
            ckpt_path.with_suffix(".tmp").replace(ckpt_path)
        if step + 1 in cfg.save_steps:
            torch.save({"model": model.state_dict(), "model_config": asdict(model_cfg), "config": asdict(cfg),
                        "step": step + 1, "train_min": round((time.perf_counter() - t_start) / 60, 1)},
                       run_dir / f"step{step + 1}.pt")
    train_min = (time.perf_counter() - t_start) / 60

    torch.save({"model": model.state_dict(), "model_config": asdict(model_cfg), "config": asdict(cfg)},
               run_dir / "final.pt")
    t0 = time.perf_counter()
    final = evaluate(stopped_at or cfg.steps, cfg.final_eval_limit)
    result = {"name": cfg.name, "init": cfg.init, **final, "history": history, "steps": cfg.steps, "stopped_at": stopped_at,
              "train_min": round(train_min, 1), "eval_s": round(time.perf_counter() - t0),
              "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "config": asdict(cfg)}
    with open(ROOT / "results/rl.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
