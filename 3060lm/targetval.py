"""
Target-text validation BPB: does BPB on text like what the model must produce after post-training predict post-training
results better than BPB on general text?

Sets, all from training splits we never report and never pretrain on (SFT and RL do use some of them):
  gsm8k-train   GSM8K's 7,473 training problems with their worked solutions ("Question: ...\nAnswer: ..."), calculator
                annotations removed and "#### 72" written as "The answer is 72."
  mbpp-train    MBPP's 374 training problems: the task as a comment, the reference solution, its three tests
  py-docstring  functions with docstrings from python-edu's val split (code that does a stated task), up to 2 MB

Each set is tokenized with the checkpoint's own tokenizer (data/target/<tokenizer>/<set>), so BPB compares across
tokenizers. General BPB (FineWeb-Edu, ClimbMix, FineMath, python-edu: first 2M tokens of val) is scored alongside.

Usage: python targetval.py ../training_runs/<name>/final.pt [more ...]   # appends to results/targetval.jsonl
       python targetval.py --analyze   # correlations with results/downstream.jsonl
"""
import ast
import json
import math
from pathlib import Path
import re
import sys
import textwrap

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).parent.parent
TOKENIZED = {"tokenizer/stem32k.json": "tokenized", "tokenizer/stem32k-v2.json": "tokenized-v2"}
GENERAL = ["fineweb-edu", "climbmix", "finemath", "python-edu"]
TARGETS = ["gsm8k-train", "mbpp-train", "py-docstring"]
BOS = 0
DOCSTRING_BYTES = 2_000_000


def gsm8k_docs() -> list[str]:
    rows = pq.read_table(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").to_pylist()
    docs = []
    for r in rows:
        answer = re.sub(r"<<[^>]*>>", "", r["answer"])
        answer = re.sub(r"\n#### (.+)$", r"\nThe answer is \1.", answer.strip())
        docs.append(f"Question: {r['question']}\nAnswer: {answer}")
    return docs


def mbpp_docs() -> list[str]:
    rows = pq.read_table(ROOT / "data/raw/mbpp/full/train-00000-of-00001.parquet").to_pylist()
    return [f"# {r['text']}\n{r['code'].strip()}\n\n" + "\n".join(r["test_list"]) for r in rows]


def docstring_docs() -> list[str]:
    """Functions with docstrings from python-edu's val documents, in order, until DOCSTRING_BYTES."""
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer/stem32k-v2.json"))
    ids = np.fromfile(ROOT / "data/tokenized-v2/python-edu/val.bin", dtype=np.uint16)
    starts = np.flatnonzero(ids == BOS).tolist() + [len(ids)]
    docs, size = [], 0
    for a, b in zip(starts, starts[1:]):
        source = tokenizer.decode(ids[a + 1:b].tolist())
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node):
                segment = ast.get_source_segment(source, node)
                if segment and 100 <= len(segment) <= 4000:
                    docs.append(textwrap.dedent(" " * node.col_offset + segment))
                    size += len(docs[-1].encode())
        if size >= DOCSTRING_BYTES:
            break
    return docs


def build(tokenizer_path: str) -> Path:
    """data/target/<tokenizer>/<set>/{val.bin,meta.json}, made once per tokenizer."""
    out = ROOT / "data/target" / Path(tokenizer_path).stem
    if all((out / name / "meta.json").exists() for name in TARGETS):
        return out
    tokenizer = Tokenizer.from_file(str(ROOT / tokenizer_path))
    for name, make in zip(TARGETS, [gsm8k_docs, mbpp_docs, docstring_docs]):
        docs = make()
        ids = [i for d in docs for i in [BOS] + tokenizer.encode(d).ids]
        (out / name).mkdir(parents=True, exist_ok=True)
        np.array(ids, dtype=np.uint16).tofile(out / name / "val.bin")
        meta = {"docs": len(docs), "val_tokens": len(ids), "val_bytes": sum(len(d.encode()) for d in docs)}
        (out / name / "meta.json").write_text(json.dumps(meta, indent=2))
        print(tokenizer_path, name, meta, flush=True)
    return out


def score(checkpoint: str) -> dict:
    import torch
    from evaluate import load_model
    from train import Config, evaluate_bpb
    model = load_model(checkpoint)
    tokenizer_path = model.config.tokenizer or "tokenizer/stem32k.json"
    target_dir = build(tokenizer_path)
    result = {"checkpoint": str(Path(checkpoint).resolve().relative_to(ROOT)), "tokenizer": tokenizer_path}
    for data_dir, names, max_tokens in [(ROOT / "data" / TOKENIZED[tokenizer_path], GENERAL, 2_000_000),
                                        (target_dir, TARGETS, 10 ** 9)]:
        cfg = Config(data_dir=str(data_dir), eval_mix={n: 1.0 for n in names}, eval_max_tokens=max_tokens,
                     eval_seq_len=512, eval_batch_size=32)
        bpb = evaluate_bpb(model, cfg)
        result.update({n: round(bpb[n], 4) for n in names})
    print(json.dumps(result), flush=True)
    with open(ROOT / "results/targetval.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    del model
    torch.cuda.empty_cache()
    return result


def analyze():
    """
    Across base runs with a short downstream SFT (results/downstream.jsonl, 512-context SFT), the correlation of each
    BPB with GSM8K, SVAMP and reading after SFT, and the partial correlation given FineWeb-Edu BPB: whether a target set
    says something the general score doesn't.
    """
    bpb = {}
    for line in open(ROOT / "results/targetval.jsonl"):
        r = json.loads(line)
        bpb[Path(r["checkpoint"]).parent.name] = r
    downstream = {}
    for line in open(ROOT / "results/downstream.jsonl"):
        r = json.loads(line)
        if r.get("seq_len", 512) == 512 and r["run"] in bpb:
            downstream[r["run"]] = {"gsm8k": r["gsm8k"]["accuracy"], "svamp": r["svamp"]["accuracy"],
                                    "reading": r["reading"]["correct"], "chat_loss": r["chat_val_loss"]}
    runs = sorted(downstream)
    print(f"{len(runs)} runs: {', '.join(runs)}")

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def residual(y, x):
        slope, intercept = np.polyfit(x, y, 1)
        return np.asarray(y) - (slope * np.asarray(x) + intercept)

    base = [bpb[r]["fineweb-edu"] for r in runs]
    metrics = ["gsm8k", "svamp", "reading", "chat_loss"]
    print(f"{'BPB set':<14}" + "".join(f"{m:>12}" for m in metrics) + "   | partial, given fineweb-edu BPB")
    for name in GENERAL + TARGETS:
        x = [bpb[r][name] for r in runs]
        raw = [corr(x, [downstream[r][m] for r in runs]) for m in metrics]
        partial = [corr(residual(x, base), residual([downstream[r][m] for r in runs], base)) if name != "fineweb-edu"
                   else math.nan for m in metrics]
        print(f"{name:<14}" + "".join(f"{v:>12.2f}" for v in raw) + "   | " + " ".join(f"{v:>6.2f}" for v in partial))


if __name__ == "__main__":
    if "--analyze" in sys.argv:
        analyze()
    for checkpoint in [a for a in sys.argv[1:] if not a.startswith("--")]:
        score(checkpoint)
