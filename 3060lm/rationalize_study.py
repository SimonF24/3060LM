"""
Rationalization diagnostic (STaR, Zelikman et al. 2022; RESULTS.md, token-level credit): on GSM8K training problems the
model never solves in `group` samples, does showing it the answer (and its failed attempt) yield verified correct
solutions that plain resampling doesn't? Those solutions, trained on under the plain prompt, would be new SFT data
from the hardest problems.

Conditions, `k` samples each, T=1.0, with the Python tool:
  control   the plain prompt again (fresh samples)
  hint      the question with "(The correct answer is X.)"
  correct   the question, one of its failed attempts, and the answer: "correct the solution"
A sample counts if it ends, its final answer is right, its program's output is right, and the program doesn't
hard-code: no assignment of a literal number found in neither the question nor an earlier line, and the answer
itself appears in the program only if it's in the question. Reports per condition: share of problems with at least
one counted sample, share of samples counted, hard-coded rejections, and (correct) replies that copy the attempt.

  rework    the format correction_data.py trains on: question, "My attempt:" the failed reply, the answer
Usage: python rationalize_study.py [checkpoint] [--problems=300 --group=16 --k=16 --start=2000
           --conditions=control,hint,correct]
"""
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from chat import extract_number, generate, model_tokenizer, prompt_ids
from credit_study import numbers
from evaluate import load_model
from mc_credit_study import PROGRAM, program_right
from rl import reward, train_problems

ROOT = Path(__file__).parent.parent
TEMPLATES = {
    "control": "{question}",
    "hint": "{question}\n\n(The correct answer is {answer:g}.)",
    "correct": ("Given this question: {question}\n\nA student generated this attempt at a solution:\n{attempt}\n\n"
                "But knowing the answer is {answer:g}, correct the solution."),
    # the format correction_data.py trains on (sft-rework-*)
    "rework": "{question}\n\nMy attempt:\n{attempt}\n\nThe correct answer is {answer:g}. Find the mistake and fix the program.",
}


def hard_coded(text: str, question: str, answer: float) -> bool:
    match = PROGRAM.search(text)
    if not match:
        return False
    seen = numbers(question)
    if f"{answer:g}" not in seen and f"{answer:g}" in numbers(match.group(1)):
        return True
    for line in match.group(1).split("\n"):
        lit = re.fullmatch(r"\s*\w+\s*=\s*(-?\d[\d,]*\.?\d*)\s*", line)
        if lit and numbers(lit.group(1)) - seen:
            return True
        seen |= numbers(line)
    return False


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")),
                      str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    n, group, k, start = (int(args.get(x, d)) for x, d in [("problems", 300), ("group", 16), ("k", 16), ("start", 2000)])
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    pool = train_problems()[start:start + n]
    prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _ in pool for _ in range(group)]
    torch.manual_seed(4)
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    texts = [tok.decode(r["tokens"]) for r in replies]
    right = np.array([bool(r["ended"]) and bool(reward(t, pool[i // group][1])) for i, (r, t) in enumerate(zip(replies, texts))])
    grid = right.reshape(n, group)
    hard = []
    for p in range(n):
        if grid[p].any():
            continue
        attempt = next((texts[p * group + j] for j in range(group) if replies[p * group + j]["ended"]), None)
        if attempt is not None:
            hard.append((pool[p][0], pool[p][1], attempt))
    result = {"checkpoint": checkpoint, "problems": n, "group": group, "k": k,
              "accuracy": round(float(right.mean()), 4), "hard_problems": len(hard)}
    print(f"{n} problems x {group}: {right.mean():.1%} right; {len(hard)} with none right", flush=True)

    conditions = args.get("conditions", "control,hint,correct").split(",")
    for name, template in [(c, TEMPLATES[c]) for c in conditions]:
        cond_prompts = [prompt_ids(tok, [{"role": "user", "content": template.format(
            question=q, answer=a, attempt=att)}]) for q, a, att in hard for _ in range(k)]
        torch.manual_seed(5)
        outs = generate(model, cond_prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
        counted = np.zeros((len(hard), k), bool)
        rejected_hard_coded = copies = answer_right = 0
        examples = []
        for m, out in enumerate(outs):
            q, a, att = hard[m // k]
            text = tok.decode(out["tokens"])
            ok = bool(out["ended"]) and bool(reward(text, a))
            answer_right += ok
            if not ok or not program_right(text, a):
                continue
            if hard_coded(text, q, a):
                rejected_hard_coded += 1
                continue
            if PROGRAM.search(att) and PROGRAM.search(text) and PROGRAM.search(att).group(1) == PROGRAM.search(text).group(1):
                copies += 1
            counted[m // k, m % k] = True
            if len(examples) < 2:
                examples.append(text[:400])
        result[name] = {"problems_solved": round(float(counted.any(1).mean()), 4),
                        "samples_counted": round(float(counted.mean()), 4),
                        "final_answer_right": round(answer_right / len(outs), 4),
                        "rejected_hard_coded": rejected_hard_coded, "copies_of_attempt": copies}
        print(name, json.dumps(result[name]), flush=True)
        for e in examples:
            print("   example:", repr(e), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps({"study": "rationalize", "conditions": conditions, **result}) + "\n")


if __name__ == "__main__":
    main()
