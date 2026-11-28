"""
Diagnostic for token-level credit from privileged context (RESEARCH.md, RL item 6): before any training, does the model
shown the reference solution (the teacher) say where a wrong reply goes wrong?

The model samples replies (T=1.0, with the Python tool) to GSM8K training questions. Each reply's own tokens (the
ones it sampled, not tool output, and not the final "#### answer", which a teacher told the answer would trivially
judge) are scored under the student prompt (the question) and under teacher prompts with privileged context:
  reference   the question plus GSM8K's worked solution
  answer      the question plus the correct answer only
delta = log q(token | teacher prompt) - log p(token | question). Reports:
  separation     AUROC of a reply's mean delta for telling right replies (higher) from wrong ones
  foreign        in wrong replies, mean delta on the digits of numbers that appear in neither the question nor the
                 reference solution (likely the mistake: TinyGSM-style code takes its constants from the question),
                 against other numbers' digits and non-number tokens
  argmin         in wrong replies with a foreign number, how often the reply's lowest-delta token is in one, against
                 the share of its tokens that are (chance)

Usage: python credit_study.py [checkpoint] [--problems=300 --k=4]   # appends to results/credit_study.jsonl
"""
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(a random positive scores above a random negative), ties counting half."""
    if not pos or not neg:
        return float("nan")
    values = np.array(pos + neg)
    ranks = values.argsort().argsort().astype(float) + 1
    for v in np.unique(values):  # average ranks of ties
        tie = values == v
        ranks[tie] = ranks[tie].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".").lstrip("0") or "0" for n in re.findall(r"\d[\d,]*\.?\d*", text)}


@torch.no_grad()
def token_logprobs(model, prefix: list[int], reply: list[int]) -> np.ndarray:
    x = torch.tensor([prefix + reply], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x[:, :-1]).float()
    logp = F.log_softmax(logits[0, len(prefix) - 1:], dim=-1)
    return logp.gather(1, torch.tensor(reply, device="cuda")[:, None])[:, 0].cpu().numpy()


def main():
    from chat import extract_number, generate, model_tokenizer, prompt_ids
    from evaluate import load_model
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")), str(ROOT / "training_runs/current/final.pt"))
    n_problems, k = int(args.get("problems", 300)), int(args.get("k", 4))
    model = load_model(checkpoint)
    tokenizer = model_tokenizer(model)
    rows = pq.read_table(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").to_pylist()[:n_problems]
    problems = []
    for r in rows:
        solution = re.sub(r"<<[^>]*>>", "", r["answer"]).strip()
        gold = float(solution.rsplit("####", 1)[1].replace(",", "").strip())
        solution = re.sub(r"\n#### (.+)$", r"\nThe answer is \1.", solution)
        problems.append((r["question"], gold, solution))
    student = [prompt_ids(tokenizer, [{"role": "user", "content": q}]) for q, _, _ in problems]
    teachers = {
        "reference": [prompt_ids(tokenizer, [{"role": "user", "content": f"{q}\n\nA correct solution, for reference:\n{s}"}])
                      for q, _, s in problems],
        "answer": [prompt_ids(tokenizer, [{"role": "user", "content": f"{q}\n\nThe correct answer is {g:g}."}])
                   for q, g, _ in problems],
    }
    torch.manual_seed(0)
    replies = generate(model, [p for p in student for _ in range(k)], 320, temperature=1.0, top_k=0,
                       tokenizer=tokenizer, details=True)
    stats = {name: {"right": [], "wrong": [], "foreign": [], "other_num": [], "non_num": [], "argmin_hit": [],
                    "chance": []} for name in teachers}
    n_right = n_wrong = 0
    for i, reply in enumerate(replies):
        p = i // k
        question, gold, solution = problems[p]
        text = tokenizer.decode(reply["tokens"])
        answer = extract_number(text)
        right = reply["ended"] and answer is not None and math.isclose(float(answer), gold, abs_tol=1e-4)
        n_right += right
        n_wrong += not right
        tokens = reply["tokens"]
        # The tokens to judge: sampled by the model, before the final "####"
        cut = len(tokens)
        for j in range(len(tokens) - 1, -1, -1):
            if "####" in tokenizer.decode(tokens[j:]):
                cut = j
                break
        keep = [j for j in range(cut) if reply["sampled"][j]]
        if len(keep) < 3:
            continue
        # Digit tokens and the number each belongs to
        pieces = [tokenizer.decode([t]) for t in tokens]
        known = numbers(question) | numbers(solution)
        kind = ["non_num"] * len(tokens)
        j = 0
        while j < len(tokens):
            if pieces[j].strip().isdigit() or (pieces[j] == "." and j > 0 and pieces[j - 1].strip().isdigit()):
                start = j
                while j < len(tokens) and (pieces[j].strip().isdigit() or pieces[j] in (".", ",")):
                    j += 1
                value = "".join(pieces[start:j]).strip().replace(",", "").rstrip(".").lstrip("0") or "0"
                for m in range(start, j):
                    kind[m] = "other_num" if value in known else "foreign"
            else:
                j += 1
        base = token_logprobs(model, student[p], tokens)
        for name, prompts in teachers.items():
            delta = token_logprobs(model, prompts[p], tokens) - base
            mean = float(delta[keep].mean())
            stats[name]["right" if right else "wrong"].append(mean)
            if not right:
                for j in keep:
                    stats[name][kind[j]].append(float(delta[j]))
                foreign = [j for j in keep if kind[j] == "foreign"]
                if foreign:
                    lowest = min(keep, key=lambda j: delta[j])
                    stats[name]["argmin_hit"].append(kind[lowest] == "foreign")
                    stats[name]["chance"].append(len(foreign) / len(keep))
    result = {"checkpoint": checkpoint, "problems": n_problems, "k": k, "right": n_right, "wrong": n_wrong}
    for name, s in stats.items():
        mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None
        result[name] = {"separation_auroc": round(auroc(s["right"], s["wrong"]), 4),
                        "mean_delta_right": mean(s["right"]), "mean_delta_wrong": mean(s["wrong"]),
                        "delta_foreign_digits": mean(s["foreign"]), "delta_other_digits": mean(s["other_num"]),
                        "delta_non_numbers": mean(s["non_num"]),
                        "argmin_on_foreign": mean(s["argmin_hit"]), "argmin_chance": mean(s["chance"]),
                        "wrong_with_foreign": len(s["argmin_hit"])}
        print(name, json.dumps(result[name]), flush=True)
    print(f"{n_right} right, {n_wrong} wrong", flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
