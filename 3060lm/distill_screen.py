"""
Screen of teacher contexts for on-policy distillation (rl.py --distill_template), on planted bugs (planted_bug_study.py).
At the first token where a planted-bug reply differs from the correct reply it was made from, does the teacher (the
start checkpoint with privileged context) prefer the original token over the planted one more than the student (the
same model, question only) does? And how hard does the teacher pull elsewhere, where nothing is wrong?

Per template: share of bugs where the teacher's log-prob margin (original minus planted token) beats the student's,
and the mean margin gain, and the same against the placebo context (as much extra text, no information), the fair
baseline since the correct replies were sampled from the student; the reverse KL(student || teacher) at the bug position, and its mean over the other judged
positions of the correct replies (the pull where there's nothing to fix: style, shortcuts, noise). A useful teacher
has a large margin gain and a high ratio of KL at the bug to KL elsewhere.

Usage: python distill_screen.py [checkpoint] [--problems=64 --group=16 --max_replies=150]
       python distill_screen.py --wrong=answer,prose,prose_code   # the wrong-information control instead
"""
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from chat import PAD, generate, model_tokenizer, prompt_ids
from evaluate import load_model
from planted_bug_study import plant
from rl import DISTILL_TEMPLATES, gsm8k_solutions, reward, teacher_prompt, train_problems

ROOT = Path(__file__).parent.parent


@torch.no_grad()
def log_dists(model, pairs: list[tuple[list[int], list[int]]], batch: int = 8) -> list[torch.Tensor]:
    """For each (prefix, reply): log-probabilities over the vocabulary for each reply position (reply_len, vocab), on CPU in fp16."""
    out = []
    for b in range(0, len(pairs), batch):
        chunk = pairs[b:b + batch]
        width = max(len(p) + len(r) for p, r in chunk)
        x = torch.full((len(chunk), width), PAD, dtype=torch.long)
        for n, (p, r) in enumerate(chunk):
            x[n, :len(p) + len(r)] = torch.tensor(p + r)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1].cuda()).float()
        for n, (p, r) in enumerate(chunk):
            out.append(F.log_softmax(logits[n, len(p) - 1:len(p) - 1 + len(r)], -1).half().cpu())
    return out


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    checkpoint = next((a for a in sys.argv[1:] if not a.startswith("--")),
                      str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    n_problems, group, max_replies = int(args.get("problems", 64)), int(args.get("group", 16)), int(args.get("max_replies", 150))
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
    cases = []  # (kind, reply index, original tokens, first differing position, planted token)
    for kind in ["number", "operator", "variable"]:
        for i in right:
            if sum(c[0] == kind for c in cases) >= max_replies:
                break
            original_text = tok.decode(replies[i]["tokens"])
            planted = plant(original_text, kind, rng)
            if planted is None:
                continue
            original, edited = tok.encode(original_text).ids, tok.encode(planted[0]).ids
            diff = next((j for j, (a, b) in enumerate(zip(original, edited)) if a != b), None)
            if diff is None:
                continue
            cases.append((kind, i, original, diff, edited[diff]))
    print({k: sum(c[0] == k for c in cases) for k in ["number", "operator", "variable"]}, "planted bugs", flush=True)

    student = log_dists(model, [(prompts[i], orig) for _, i, orig, _, _ in cases])
    # The correct replies were sampled from the student, which inflates its margins on them, so any change of context
    # lowers them; the placebo (as much extra context, no information) is the fair baseline for a teacher
    placebo = log_dists(model, [(teacher_prompt(tok, "placebo", pool[i // group][0], pool[i // group][1]), orig)
                                for _, i, orig, _, _ in cases])
    result = {"checkpoint": checkpoint, "cases": len(cases)}
    if "wrong" in args:
        # Wrong-information control: the same template with the information of the next problem in the pool (its
        # answer, its solution), so the context changes the model about as much but says nothing true about this
        # reply. A teacher that uses the information prefers the original token over the planted one more with the
        # right information than with the wrong one
        for template in args["wrong"].split(","):
            right_t = log_dists(model, [(teacher_prompt(tok, template, pool[i // group][0], pool[i // group][1],
                                                        pool[i // group][2]), orig) for _, i, orig, _, _ in cases])
            wrong_t = log_dists(model, [(teacher_prompt(tok, template, pool[i // group][0],
                                                        pool[(i // group + 1) % len(pool)][1],
                                                        pool[(i // group + 1) % len(pool)][2]), orig)
                                        for _, i, orig, _, _ in cases])
            rows = {"number": [], "operator": [], "variable": []}
            for (kind, i, orig, diff, bad), lr, lw in zip(cases, right_t, wrong_t):
                lr, lw = lr[diff].float(), lw[diff].float()
                m_r, m_w = (lr[orig[diff]] - lr[bad]).item(), (lw[orig[diff]] - lw[bad]).item()
                rows[kind].append((m_r > m_w, m_r - m_w, lr.argmax().item() == orig[diff],
                                   lw.argmax().item() == orig[diff]))
            result[template] = {}
            for kind, r in rows.items():
                a = np.array(r, dtype=float)
                result[template][kind] = {"right_beats_wrong": round(float(a[:, 0].mean()), 3),
                                          "margin_right_minus_wrong": round(float(a[:, 1].mean()), 3),
                                          "top1_is_original_right": round(float(a[:, 2].mean()), 3),
                                          "top1_is_original_wrong": round(float(a[:, 3].mean()), 3)}
            print(template, "right vs wrong information", json.dumps(result[template]), flush=True)
        with open(ROOT / "results/credit_study.jsonl", "a") as f:
            f.write(json.dumps({"study": "distill_screen_wrong_info", **result}) + "\n")
        return
    for template in DISTILL_TEMPLATES:
        teacher = log_dists(model, [(teacher_prompt(tok, template, pool[i // group][0], pool[i // group][1],
                                                    pool[i // group][2]), orig) for _, i, orig, _, _ in cases])
        rows = {"number": [], "operator": [], "variable": []}
        for (kind, i, orig, diff, bad), ls, lt, lp in zip(cases, student, teacher, placebo):
            ls, lt, lp = ls.float(), lt.float(), lp.float()
            margin_s = (ls[diff, orig[diff]] - ls[diff, bad]).item()
            margin_t = (lt[diff, orig[diff]] - lt[diff, bad]).item()
            margin_p = (lp[diff, orig[diff]] - lp[diff, bad]).item()
            kl = (ls.exp() * (ls - lt)).sum(-1)  # reverse KL(student || teacher) per position
            text = tok.decode(orig)
            cut = text.find("####")
            n_judged = len(tok.encode(text[:cut]).ids) if cut >= 0 else len(orig)
            others = [j for j in range(n_judged) if j != diff]
            rows[kind].append((margin_t > margin_s, margin_t - margin_s, kl[diff].item(),
                               kl[others].mean().item() if others else 0.0, margin_t > margin_p, margin_t - margin_p))
        result[template] = {}
        for kind, r in rows.items():
            a = np.array(r)
            result[template][kind] = {"teacher_beats_student": round(float(a[:, 0].mean()), 3),
                                      "margin_gain": round(float(a[:, 1].mean()), 3),
                                      "kl_at_bug": round(float(a[:, 2].mean()), 4),
                                      "kl_elsewhere": round(float(a[:, 3].mean()), 4),
                                      "focus": round(float(a[:, 2].mean() / max(a[:, 3].mean(), 1e-9)), 2),
                                      "beats_placebo": round(float(a[:, 4].mean()), 3),
                                      "margin_vs_placebo": round(float(a[:, 5].mean()), 3)}
        print(template, json.dumps(result[template]), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps({"study": "distill_screen", **result}) + "\n")


if __name__ == "__main__":
    main()
