"""
Monte Carlo credit diagnostic (RESULTS.md, token-level credit): does the success rate of continuations from each
line of a wrong reply say where it went wrong, better than the reference-conditioned teacher does?

Our model samples replies (T=1.0) to GSM8K training problems; wrong replies in groups with signal are judged. A reply's
cut points are the starts of its program's lines, from the first line of the function body to the closing fence. From
each cut, k continuations are sampled (T=1.0) and their programs run; the value of a cut is the share whose output is
the right answer (the full reply's own program, at the last cut, is 0 by definition for a wrong reply). A line's credit
is the drop in value across it, and the blamed line is the one with the largest drop. Compared, line by line on the
same replies, with the teacher's delta (GSM8K's solution in the prompt, as rl.py's CREDIT_PROMPT): the line holding the
reply's lowest-z token.

Measures: how often the blamed line contains a number in neither the question nor the reference solution (the
likely mistake), against chance (the share of judged lines that do), on wrong replies with such a line; and how
concentrated the drop is (the largest single drop as a share of the value lost over the reply).

Usage: python mc_credit_study.py [checkpoint] [--problems=64 --group=16 --k=4]   # appends to results/credit_study.jsonl
"""
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from chat import generate, model_tokenizer, prompt_ids, python_tool
from credit_study import numbers
from evaluate import load_model
from rl import CREDIT_PROMPT, gsm8k_solutions, reply_logprobs, reward, train_problems

ROOT = Path(__file__).parent.parent
PROGRAM = re.compile(r"```python\n(.*?)```\n>>> ([A-Za-z_]\w*)\(\)\n", re.S)


def program_right(text: str, gold: float) -> bool:
    match = PROGRAM.search(text)
    if not match:
        return False
    out = python_tool(match.group(1), match.group(2)).strip()
    try:
        return abs(float(out.replace(",", "")) - gold) < 1e-4
    except ValueError:
        return False


def line_cuts(tokenizer, tokens: list[int]) -> list[int]:
    """Token indices where the program's lines start: after 'def ...:\\n', through the closing fence."""
    cuts, in_body = [], False
    for j in range(1, len(tokens) + 1):
        text = tokenizer.decode(tokens[:j])
        if not text.endswith("\n"):
            continue
        last_line = text[:-1].rsplit("\n", 1)[-1]
        if not in_body and last_line.startswith("def ") and "```python" in text:
            in_body = True
            cuts.append(j)
        elif in_body:
            cuts.append(j)
            if last_line.strip() == "```" or last_line.strip().startswith("return"):
                break
    return cuts


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")),
                      str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    n_problems, group, k = int(args.get("problems", 64)), int(args.get("group", 16)), int(args.get("k", 4))
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    solutions = gsm8k_solutions()
    pool = [(q, a, solutions[q]) for q, a in train_problems()[1000:1000 + n_problems]]
    prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _, _ in pool for _ in range(group)]
    torch.manual_seed(3)  # the same replies as credit_code_study.py --set=gsm8k and credit_teacher_study.py
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    right = np.array([bool(r["ended"]) and bool(reward(tok.decode(r["tokens"]), pool[i // group][1]))
                      for i, r in enumerate(replies)])
    signal = np.repeat(right.reshape(n_problems, group).std(1) > 0, group)
    wrong = [i for i in range(len(replies)) if signal[i] and not right[i]]

    # Cut points and the line each reply token belongs to
    info = {}
    for i in wrong:
        tokens = replies[i]["tokens"]
        cuts = line_cuts(tok, tokens)
        if len(cuts) < 3:
            continue
        info[i] = cuts
    t0 = time.perf_counter()
    jobs = [(i, c) for i, cuts in info.items() for c in cuts[:-1]]  # the last cut's value is the reply's own: 0
    rollout_prompts = [prompts[i] + replies[i]["tokens"][:c] for i, c in jobs for _ in range(k)]
    rollouts = generate(model, rollout_prompts, 200, temperature=1.0, top_k=0, batch_size=128, tokenizer=tok,
                        details=True)
    gen_s = time.perf_counter() - t0
    value = {}
    for n, (i, c) in enumerate(jobs):
        texts = [tok.decode(replies[i]["tokens"][:c] + rollouts[n * k + m]["tokens"]) for m in range(k)]
        value[(i, c)] = float(np.mean([program_right(t, pool[i // group][1]) for t in texts]))

    # The teacher's delta on the same replies
    judged = list(info)
    student = reply_logprobs(model, [(prompts[i], replies[i]["tokens"]) for i in judged])
    teacher = reply_logprobs(model, [(prompt_ids(tok, [{"role": "user", "content": CREDIT_PROMPT.format(
        question=pool[i // group][0], solution=pool[i // group][2])}]), replies[i]["tokens"]) for i in judged])

    mc_hit, teacher_hit, chance, concentration, start_values, no_drop = [], [], [], [], [], 0
    for i, p, q in zip(judged, student, teacher):
        tokens, cuts = replies[i]["tokens"], info[i]
        question, _, solution = pool[i // group]
        known = numbers(question) | numbers(solution)
        lines = [tok.decode(tokens[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
        foreign = [bool(numbers(line) - known) for line in lines]
        values = [value[(i, c)] for c in cuts[:-1]] + [0.0]
        drops = np.array([values[m] - values[m + 1] for m in range(len(lines))])
        start_values.append(values[0])
        if values[0] > 0:
            concentration.append(float(drops.max() / values[0]))
        if not any(foreign):
            continue
        chance.append(float(np.mean(foreign)))
        if drops.max() <= 0:
            no_drop += 1  # every continuation failed from the start: no line to blame
            mc_hit.append(False)
        else:
            mc_hit.append(foreign[int(np.argmax(drops))])
        # Teacher: the line holding the lowest-z token among the program's lines
        d = q - p
        span = np.arange(cuts[0], cuts[-1])
        d_span = d[span]
        z = (d_span - d_span.mean()) / max(d_span.std(), 1e-6)
        lowest = span[int(np.argmin(z))]
        line_of = int(np.searchsorted(cuts, lowest, side="right") - 1)
        teacher_hit.append(foreign[min(line_of, len(lines) - 1)])
    result = {"checkpoint": checkpoint, "problems": n_problems, "group": group, "k": k, "wrong_judged": len(judged),
              "with_foreign_line": len(chance), "rollouts": len(rollout_prompts), "rollout_gen_s": round(gen_s),
              "mc_blamed_line_foreign": round(float(np.mean(mc_hit)), 4),
              "teacher_blamed_line_foreign": round(float(np.mean(teacher_hit)), 4),
              "line_chance": round(float(np.mean(chance)), 4),
              "no_drop_share": round(no_drop / max(len(chance), 1), 4),
              "mean_start_value": round(float(np.mean(start_values)), 4),
              "mean_top_drop_share": round(float(np.mean(concentration)), 4) if concentration else None,
              "mean_lines": round(float(np.mean([len(c) - 1 for c in info.values()])), 2)}
    print(json.dumps(result), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps({"study": "mc_credit", **result}) + "\n")


if __name__ == "__main__":
    main()
