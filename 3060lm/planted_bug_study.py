"""
Planted-bug comparison of credit signals (RESULTS.md, token-level credit): with the wrong line known exactly, which
signal finds it, the reference-conditioned teacher or Monte Carlo prefix values?

Our model's correct replies to GSM8K training problems get one edit in one assignment line of their program, kept
only if the program's output changes (so the reply is now wrong because of that line):
  number    a number in the line becomes another (n+1, or n*2 for n=1), a value in neither question nor reference
  operator  one of * / + - in the line becomes its counterpart (* and /, + and -); every number stays familiar
  variable  a reference to a variable becomes another variable defined earlier (used by distill_screen.py)
The reply's tool output and final answer are rewritten to the edited program's output. Then:
  teacher   the line holding the lowest-z token of delta (log-prob with GSM8K's solution in the prompt minus without)
  mc        the line with the largest drop in the success rate of k continuations sampled from its start
  chance    1 / the program's line count
Accuracy is how often the blamed line is the edited one.

Usage: python planted_bug_study.py [checkpoint] [--problems=64 --group=16 --k=8 --max_replies=200]
"""
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch

from chat import generate, model_tokenizer, prompt_ids, python_tool
from evaluate import load_model
from mc_credit_study import PROGRAM, line_cuts, program_right
from rl import CREDIT_PROMPT, gsm8k_solutions, reply_logprobs, reward, train_problems

ROOT = Path(__file__).parent.parent
SWAP = {"*": "/", "/": "*", "+": "-", "-": "+"}


def plant(text: str, kind: str, rng: random.Random):
    """(edited reply text, edited body line index) or None. Body lines: after 'def ...:', through 'return'."""
    match = PROGRAM.search(text)
    if not match:
        return None
    code, name = match.group(1), match.group(2)
    lines = code.split("\n")
    body_start = next((n + 1 for n, line in enumerate(lines) if line.startswith("def ")), None)
    if body_start is None:
        return None
    body = []
    for n in range(body_start, len(lines)):
        body.append(n)
        if lines[n].strip().startswith("return"):
            break
    candidates = [n for n in body if "=" in lines[n] and not lines[n].strip().startswith(("return", "#"))]
    rng.shuffle(candidates)
    original = python_tool(code, name).strip()
    for n in candidates:
        line = lines[n]
        lhs, rhs = line.split("=", 1)
        if kind == "number":
            spots = list(re.finditer(r"(?<![\w.])\d+(\.\d+)?(?![\w.])", rhs))
            if not spots:
                continue
            m = rng.choice(spots)
            value = float(m.group())
            new = value * 2 if value == 1 else value + 1
            new_text = f"{new:g}"
            rhs = rhs[:m.start()] + new_text + rhs[m.end():]
        elif kind == "variable":
            # a reference to one variable becomes another defined earlier in the function
            defined = [re.match(r"\s*(\w+)\s*=", lines[b]).group(1) for b in body[:body.index(n)]
                       if re.match(r"\s*(\w+)\s*=", lines[b])]
            spots = [m for m in re.finditer(r"\b[A-Za-z_]\w*\b", rhs) if m.group() in defined]
            others = lambda name: [v for v in dict.fromkeys(defined) if v != name]
            spots = [m for m in spots if others(m.group())]
            if not spots:
                continue
            m = rng.choice(spots)
            rhs = rhs[:m.start()] + rng.choice(others(m.group())) + rhs[m.end():]
        else:
            spots = [m for m in re.finditer(r"(?<=\s)[*/+\-](?=\s)", rhs)]
            if not spots:
                continue
            m = rng.choice(spots)
            rhs = rhs[:m.start()] + SWAP[m.group()] + rhs[m.end():]
        edited_lines = lines[:n] + [lhs + "=" + rhs] + lines[n + 1:]
        edited = "\n".join(edited_lines)
        out = python_tool(edited, name).strip()
        if out == original or "Error" in out:
            continue
        prefix = text[:match.start()]
        new_text = f"{prefix}```python\n{edited}```\n>>> {name}()\n{out}\n#### {out}"
        return new_text, body.index(n)
    return None


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")),
                      str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    n_problems, group, k = int(args.get("problems", 64)), int(args.get("group", 16)), int(args.get("k", 8))
    max_replies = int(args.get("max_replies", 200))
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    solutions = gsm8k_solutions()
    pool = [(q, a, solutions[q]) for q, a in train_problems()[1000:1000 + n_problems]]
    prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _, _ in pool for _ in range(group)]
    torch.manual_seed(3)
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    right = [i for i, r in enumerate(replies) if r["ended"] and reward(tok.decode(r["tokens"]), pool[i // group][1])]
    rng = random.Random(0)
    rng.shuffle(right)

    cases = []  # (kind, reply index, edited tokens, cuts, edited line)
    for kind in ["number", "operator"]:
        for i in right:
            if sum(c[0] == kind for c in cases) >= max_replies:
                break
            planted = plant(tok.decode(replies[i]["tokens"]), kind, rng)
            if planted is None:
                continue
            text, line = planted
            tokens = tok.encode(text).ids
            cuts = line_cuts(tok, tokens)
            if len(cuts) < 3 or line >= len(cuts) - 1:
                continue
            cases.append((kind, i, tokens, cuts, line))
    print({kind: sum(c[0] == kind for c in cases) for kind in ["number", "operator"]}, "planted bugs", flush=True)

    # Monte Carlo: k continuations from each cut but the last (the edited program itself, wrong by construction)
    t0 = time.perf_counter()
    jobs = [(n, c) for n, (_, _, _, cuts, _) in enumerate(cases) for c in cuts[:-1]]
    rollout_prompts = [prompts[cases[n][1]] + cases[n][2][:c] for n, c in jobs for _ in range(k)]
    rollouts = generate(model, rollout_prompts, 200, temperature=1.0, top_k=0, batch_size=128, tokenizer=tok,
                        details=True)
    gen_s = time.perf_counter() - t0
    value = {}
    for m, (n, c) in enumerate(jobs):
        _, i, tokens, _, _ = cases[n]
        gold = pool[i // group][1]
        value[(n, c)] = float(np.mean([program_right(tok.decode(tokens[:c] + rollouts[m * k + r]["tokens"]), gold)
                                       for r in range(k)]))

    student = reply_logprobs(model, [(prompts[i], tokens) for _, i, tokens, _, _ in cases])
    teacher = reply_logprobs(model, [(prompt_ids(tok, [{"role": "user", "content": CREDIT_PROMPT.format(
        question=pool[i // group][0], solution=pool[i // group][2])}]), tokens) for _, i, tokens, _, _ in cases])

    rows = {kind: {"mc": [], "teacher": [], "chance": [], "value_before": [], "value_after": []}
            for kind in ["number", "operator"]}
    for n, ((kind, i, tokens, cuts, line), p, q) in enumerate(zip(cases, student, teacher)):
        values = [value[(n, c)] for c in cuts[:-1]] + [0.0]
        drops = np.array([values[m] - values[m + 1] for m in range(len(cuts) - 1)])
        d = (q - p)[cuts[0]:cuts[-1]]
        z = (d - d.mean()) / max(d.std(), 1e-6)
        lowest = cuts[0] + int(np.argmin(z))
        teacher_line = min(int(np.searchsorted(cuts, lowest, side="right") - 1), len(cuts) - 2)
        r = rows[kind]
        r["mc"].append(int(np.argmax(drops)) == line)
        r["teacher"].append(teacher_line == line)
        r["chance"].append(1 / (len(cuts) - 1))
        r["value_before"].append(values[line])
        r["value_after"].append(values[line + 1])
    result = {"checkpoint": checkpoint, "k": k, "rollouts": len(rollout_prompts), "rollout_gen_s": round(gen_s)}
    for kind, r in rows.items():
        result[kind] = {"n": len(r["mc"]), **{key: round(float(np.mean(v)), 4) for key, v in r.items()}}
        print(kind, json.dumps(result[kind]), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps({"study": "planted_bug", **result}) + "\n")


if __name__ == "__main__":
    main()
