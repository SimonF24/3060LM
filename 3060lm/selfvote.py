"""
Majority-vote distillation data: the model samples k replies (with the Python tool) to each of a set of math training
questions, the most common '####' answer is taken as the label, and one of the replies that reach it becomes an SFT
target, so greedy decoding learns what the vote would answer. No gold answers are used: a question is kept only if
the majority holds at least min_share of the replies (and all its replies ended). Gold answers are read only to report
how often the kept majority is right.

Questions: GSM8K's training split and the TinyGSM RL pool (data/math/tinygsm_rl.jsonl, shard 12, never in SFT).
Writes data/qa/<out>.jsonl ({"messages": [...], "share", "majority", "gold"}) for prepare_sft.py --messages=<out>, and
the generation minutes to results/relabel.jsonl, which budget.py counts toward the SFT trained on it.

Usage: python selfvote.py ../training_runs/<name>/final.pt --out=vote-selfv3 [--k=8 --problems=16000 --min_share=0.5
           --tinygsm_start=0]
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).parent.parent


def questions(n: int, tinygsm_start: int = 0) -> list[tuple[str, float, str]]:
    """(question, gold, source): all of GSM8K's training split, then the TinyGSM pool from tinygsm_start, n in all."""
    from rl import train_problems
    gsm8k = [(q, a, "gsm8k") for q, a in train_problems()]
    with open(ROOT / "data/math/tinygsm_rl.jsonl") as f:
        tinygsm = [(p["question"], p["answer"], "tinygsm") for p in map(json.loads, f)][tinygsm_start:]
    return (gsm8k + tinygsm)[:n]


def main():
    from chat import extract_number, generate, model_tokenizer, prompt_ids
    from evaluate import load_model
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[2:] if "=" in a)
    checkpoint, out = sys.argv[1], args["out"]
    k, n, min_share = int(args.get("k", 8)), int(args.get("problems", 16000)), float(args.get("min_share", 0.5))
    start = time.time()
    model = load_model(checkpoint)
    tokenizer = model_tokenizer(model)
    problems = questions(n, int(args.get("tinygsm_start", 0)))  # a later round can take TinyGSM questions not yet used
    rng = np.random.default_rng(0)
    kept, stats = [], Counter()
    chunk = 2000  # questions per generate call, so progress shows and memory stays flat
    for c in range(0, len(problems), chunk):
        part = problems[c:c + chunk]
        prompts = [prompt_ids(tokenizer, [{"role": "user", "content": q}]) for q, _, _ in part for _ in range(k)]
        replies = generate(model, prompts, 320, temperature=1.0, tokenizer=tokenizer, details=True)
        for i, (question, gold, source) in enumerate(part):
            group = replies[i * k:(i + 1) * k]
            texts = [tokenizer.decode(r["tokens"]) for r in group]
            answers = [extract_number(t) if r["ended"] else None for t, r in zip(texts, group)]
            answers = [float(a) if a is not None else None for a in answers]
            votes = Counter(a for a in answers if a is not None)
            stats[f"{source}_questions"] += 1
            if not votes:
                continue
            majority, count = votes.most_common(1)[0]
            share = count / k
            right = math.isclose(majority, gold, abs_tol=1e-4)
            stats[f"{source}_majority_right"] += right
            if share < min_share:
                continue
            choice = rng.choice([j for j, a in enumerate(answers) if a is not None and a == majority])
            kept.append({"messages": [{"role": "user", "content": question},
                                      {"role": "assistant", "content": texts[choice]}],
                         "share": share, "majority": majority, "gold": gold, "source": source})
            stats[f"{source}_kept"] += 1
            stats[f"{source}_kept_right"] += right
        print(f"{c + len(part):,}/{len(problems):,} questions, {len(kept):,} kept, {(time.time() - start) / 60:.1f} min",
              flush=True)
    path = ROOT / "data/qa" / f"{out}.jsonl"
    with open(path, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    minutes = round((time.time() - start) / 60, 1)
    summary = {}
    for source in ["gsm8k", "tinygsm"]:
        q = stats[f"{source}_questions"]
        if q:
            summary[source] = {"questions": q, "majority_right": round(stats[f"{source}_majority_right"] / q, 4),
                               "kept": round(stats[f"{source}_kept"] / q, 4),
                               "kept_right": round(stats[f"{source}_kept_right"] / max(stats[f"{source}_kept"], 1), 4)}
    print(json.dumps(summary), flush=True)
    with open(ROOT / "results/relabel.jsonl", "a") as f:
        f.write(json.dumps({"out": out, "checkpoint": checkpoint, "kind": "majority vote", "k": k,
                            "min_share": min_share, "kept": len(kept), "summary": summary, "minutes": minutes}) + "\n")


if __name__ == "__main__":
    main()
