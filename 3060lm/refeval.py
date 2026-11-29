"""
Published small models scored with our own benchmark code (evaluate.score_benchmark: HellaSwag, PIQA, ARC-Easy,
ARC-Challenge; accuracy, acc_norm, acc_pmi), so they compare directly with ours rather than through numbers from
other harnesses. Each model gets its own tokenizer and its own <|endoftext|> as the leading token, as ours get theirs.

Usage: python refeval.py [hf_repo_or_local_path ...] [--batch_size=64]   # appends to results/benchmarks.jsonl
       (Pythia-160M needs --batch_size=8: at 64 its forward pass fails with "CUDA error: device not ready")
       default: GPT-2 small, Pythia-160M, SmolLM2-135M, SmolLM2-360M (data/teachers)
"""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(__file__).parent.parent
DEFAULT = ["openai-community/gpt2", "EleutherAI/pythia-160m", "HuggingFaceTB/SmolLM2-135M",
           str(ROOT / "data/teachers/SmolLM2-360M")]


class HFModel(torch.nn.Module):
    """A Hugging Face causal LM behind our model's interface: logits from token ids, config.max_seq_len."""
    def __init__(self, path: str):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.lm = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
        self.config = SimpleNamespace(max_seq_len=min(1024, self.lm.config.max_position_embeddings))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm(x).logits


class HFTokenizer:
    """tokenizers.Tokenizer's .encode(text).ids for a Hugging Face tokenizer, without added special tokens."""
    def __init__(self, path: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id

    def encode(self, text: str):
        return SimpleNamespace(ids=self.tok(text, add_special_tokens=False).input_ids)


def main():
    import evaluate
    from evaluate import FILES, score_benchmark
    evaluate.BATCH_SIZE = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--batch_size=")), 64))
    for path in [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT:
        model, tokenizer = HFModel(path), HFTokenizer(path)
        params = sum(p.numel() for p in model.parameters())
        result = {"checkpoint": Path(path).name if Path(path).exists() else path, "params_M": round(params / 1e6, 1)}
        t0 = time.perf_counter()
        with torch.no_grad():
            for name in FILES:
                result[name] = score_benchmark(model, tokenizer, name, bos_id=tokenizer.bos)
                print(path, name, result[name], flush=True)
        result["eval_s"] = round(time.perf_counter() - t0)
        with open(ROOT / "results/benchmarks.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
