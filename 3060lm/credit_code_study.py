"""
Token-credit diagnostic with a reference in the reply's own format (RESULTS.md, token-level credit): on TinyGSM RL
problems, the teacher is shown TinyGSM's Python solution instead of GSM8K's prose. Same measures as credit_study.py
and credit_balance.py, for two teachers on the same replies:
  code      the question plus TinyGSM's solution (docstring removed), in a ```python block like the model's replies
  answer    the question plus the correct answer only (the weak baseline from credit_study.py)
With --set=gsm8k: GSM8K training problems, and the teachers are the prose solution (the training runs' teacher) and
the answer, for the same measures on the setting that collapsed.
Reports, per teacher: AUROC of a reply's mean delta for right vs wrong replies; how often a wrong reply's most-blamed
token (lowest z) is a digit of a number in neither the question nor the reference (against chance); the top-blamed
token strings; and the mean z per common token in right vs wrong replies (a token marked down as much in right
replies as in wrong ones is a bias of the teacher, not a sign of mistakes).

Usage: python credit_code_study.py [checkpoint] [--problems=64 --group=16 --set=tinygsm|gsm8k]   # appends to results/credit_study.jsonl
"""
import collections
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

from chat import generate, model_tokenizer, prompt_ids
from credit_study import auroc, numbers
from evaluate import load_model
from rl import reply_logprobs, reward

ROOT = Path(__file__).parent.parent
TEACHERS = {
    "code": "{question}\n\nA correct solution, for reference:\n```python\n{code}\n```",
    "answer": "{question}\n\nThe correct answer is {answer:g}.",
}


def strip_docstring(code: str) -> str:
    return re.sub(r'\n\s*(\'\'\'|""")[\s\S]*?\1', "", code, count=1).strip()


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")),
                      str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    n_problems, group = int(args.get("problems", 64)), int(args.get("group", 16))
    which = args.get("set", "tinygsm")
    teachers = dict(TEACHERS)
    if which == "gsm8k":  # references: GSM8K's prose solutions, the teacher of the training runs
        from rl import CREDIT_PROMPT, gsm8k_solutions, train_problems
        codes = gsm8k_solutions()
        pool = [{"question": q, "answer": a} for q, a in train_problems()[1000:1000 + n_problems]]
        teachers["code"] = CREDIT_PROMPT.replace("{solution}", "{code}")
        teachers = {"prose": teachers.pop("code"), "answer": teachers["answer"]}
    else:
        pool = [json.loads(line) for line in open(ROOT / "data/math/tinygsm_rl.jsonl")][:n_problems]
        table = pq.read_table(ROOT / "data/raw/tinygsm-rl/data/train-00012-of-00017.parquet").to_pylist()
        codes = {r["question"]: strip_docstring(r["code"]) for r in table}
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    prompts = [prompt_ids(tok, [{"role": "user", "content": p["question"]}]) for p in pool for _ in range(group)]
    torch.manual_seed(3)
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    right = np.array([bool(r["ended"]) and bool(reward(tok.decode(r["tokens"]), pool[i // group]["answer"]))
                      for i, r in enumerate(replies)])
    groups = right.reshape(n_problems, group)
    signal = np.repeat(groups.std(1) > 0, group)  # replies in groups with signal, the ones RL trains on
    judged = [i for i in range(len(replies)) if signal[i]]
    print(f"{n_problems} problems x {group}: {right.mean():.1%} right, {int(signal.sum()) // group} groups with "
          f"signal, {len(judged)} replies judged", flush=True)
    student = reply_logprobs(model, [(prompts[i], replies[i]["tokens"]) for i in judged])
    result = {"checkpoint": checkpoint, "set": which, "problems": n_problems, "group": group,
              "right": int(right[judged].sum()), "wrong": int((~right[judged]).sum())}
    for name, template in teachers.items():
        teacher_prompts = [prompt_ids(tok, [{"role": "user", "content": template.format(
            question=pool[i // group]["question"], code=codes[pool[i // group]["question"]],
            answer=pool[i // group]["answer"])}]) for i in judged]
        teacher = reply_logprobs(model, [(tp, replies[i]["tokens"]) for tp, i in zip(teacher_prompts, judged)])
        means = {True: [], False: []}
        hits, chance, top = [], [], collections.Counter()
        zs = collections.defaultdict(lambda: ([], []))
        for i, p, q in zip(judged, student, teacher):
            t = replies[i]["tokens"]
            pieces = [tok.decode([x]) for x in t]
            cut = len(t)
            for j in range(len(t) - 1, -1, -1):
                if "####" in tok.decode(t[j:]):
                    cut = j
                    break
            keep = np.array([j < cut and bool(replies[i]["sampled"][j]) and not any(m in pieces[j] for m in ("```", "<<"))
                             for j in range(len(t))])
            if keep.sum() < 3:
                continue
            d = q - p
            means[bool(right[i])].append(float(d[keep].mean()))
            if d[keep].std() < 1e-6:
                continue
            z = (d - d[keep].mean()) / d[keep].std()
            for j in np.where(keep)[0]:
                zs[pieces[j]][0 if right[i] else 1].append(float(z[j]))
            if right[i]:
                continue
            question = pool[i // group]["question"]
            known = numbers(question) | numbers(codes[question])
            foreign = np.zeros(len(t), bool)
            j = 0
            while j < len(t):
                if pieces[j].strip().isdigit():
                    start = j
                    while j < len(t) and (pieces[j].strip().isdigit() or pieces[j] in (".", ",")):
                        j += 1
                    value = "".join(pieces[start:j]).strip().replace(",", "").rstrip(".").lstrip("0") or "0"
                    foreign[start:j] = value not in known
                else:
                    j += 1
            lowest = int(np.argmin(np.where(keep, z, np.inf)))
            top[pieces[lowest]] += 1
            if (keep & foreign).any():
                hits.append(bool(foreign[lowest]))
                chance.append(float((keep & foreign).sum() / keep.sum()))
        common = sorted((s for s, (r, w) in zs.items() if len(r) >= 40 and len(w) >= 40),
                        key=lambda s: -len(zs[s][0]) - len(zs[s][1]))
        gaps = {s: (float(np.mean(zs[s][0])), float(np.mean(zs[s][1]))) for s in common}
        n_wrong = sum(top.values())
        result[name] = {
            "separation_auroc": round(auroc(means[True], means[False]), 4),
            "argmin_on_foreign": round(float(np.mean(hits)), 4) if hits else None,
            "argmin_chance": round(float(np.mean(chance)), 4) if chance else None, "wrong_with_foreign": len(hits),
            "top_blamed": [(s, round(c / n_wrong, 3)) for s, c in top.most_common(8)],
            # how much of a token's z is shared by right and wrong replies (bias) vs differs (signal)
            "mean_abs_z_right": round(float(np.mean([abs(r) for r, _ in gaps.values()])), 3),
            "mean_abs_z_gap": round(float(np.mean([abs(w - r) for r, w in gaps.values()])), 3),
            "z_right_wrong": {s: [round(r, 2), round(w, 2)] for s, (r, w) in list(gaps.items())[:14]},
        }
        print(name, json.dumps(result[name]), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
