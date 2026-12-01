"""
Token-credit diagnostic with a stronger teacher (RESULTS.md, token-level credit): does a bigger model, shown the
reference, say where our model's wrong replies go wrong better than our 84M model does?

Our model samples replies (T=1.0, with the Python tool) to GSM8K training problems, 16 per problem, and the replies in
groups with signal are judged. The teacher is a Hugging Face model (default SmolLM2-1.7B) with its own tokenizer, so
delta is computed entirely inside it: its log-prob of the reply text after a prompt with privileged context minus
after the same prompt without it, both on its own tokens, then spread onto our tokens by character overlap. Contexts:
  prose     GSM8K's worked solution
  answer    the correct answer only
Our model is scored the same way (its own delta, on its tokens, chat prompts as in credit_study.py), on the same replies.
Reports per teacher and context: AUROC of a reply's mean delta for right vs wrong; how often a wrong reply's
most-blamed token (lowest z) is a digit of a number in neither the question nor the solution (against chance); the
top-blamed token strings; mean |z| in right replies (bias) and mean |z right - z wrong| over common tokens (signal);
and the teacher's scoring time per reply.

Usage: python credit_teacher_study.py [--teacher=../data/teachers/SmolLM2-1.7B --problems=64 --group=16]
"""
import collections
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from chat import generate, model_tokenizer, prompt_ids
from credit_study import auroc, numbers
from evaluate import load_model
from rl import CREDIT_PROMPT, gsm8k_solutions, reply_logprobs, reward, train_problems

ROOT = Path(__file__).parent.parent
HF_PROMPTS = {  # a base model's plain-text format; the reply follows "Answer:\n"
    None: "Question: {question}\nAnswer:\n",
    "prose": "Question: {question}\nA correct solution, for reference:\n{solution}\n\nAnswer:\n",
    "answer": "Question: {question}\nThe correct answer is {answer:g}.\nAnswer:\n",
}
OUR_PROMPTS = {"prose": CREDIT_PROMPT, "answer": "{question}\n\nThe correct answer is {answer:g}."}


@torch.no_grad()
def hf_char_logprobs(lm, hf_tok, prefix: str, text: str) -> np.ndarray:
    """Per character of text: the teacher's log-prob of the token covering it, divided by that token's length
    (so summing over a span gives the log-prob of the tokens in it). Tokens crossing into the prefix are dropped."""
    enc = hf_tok(prefix + text, return_offsets_mapping=True, add_special_tokens=False)
    ids = [hf_tok.bos_token_id or hf_tok.eos_token_id] + enc.input_ids
    x = torch.tensor([ids], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = lm(x[:, :-1]).logits.float()
    logp = -F.cross_entropy(logits[0], x[0, 1:], reduction="none").cpu().numpy()
    per_char = np.zeros(len(text))
    for lp, (a, b) in zip(logp, enc.offset_mapping):
        a, b = a - len(prefix), b - len(prefix)
        if a >= 0 and b > a:
            per_char[a:b] = lp / (b - a)
    return per_char


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    teacher_path = args.get("teacher", str(ROOT / "data/teachers/SmolLM2-1.7B"))
    n_problems, group = int(args.get("problems", 64)), int(args.get("group", 16))
    model = load_model(str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    tok = model_tokenizer(model)
    solutions = gsm8k_solutions()
    pool = [{"question": q, "answer": a, "solution": solutions[q]} for q, a in train_problems()[1000:1000 + n_problems]]
    prompts = [prompt_ids(tok, [{"role": "user", "content": p["question"]}]) for p in pool for _ in range(group)]
    torch.manual_seed(3)  # the same replies as credit_code_study.py --set=gsm8k
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    right = np.array([bool(r["ended"]) and bool(reward(tok.decode(r["tokens"]), pool[i // group]["answer"]))
                      for i, r in enumerate(replies)])
    signal = np.repeat(right.reshape(n_problems, group).std(1) > 0, group)
    judged = [i for i in range(len(replies)) if signal[i]]
    print(f"{n_problems} problems x {group}: {right.mean():.1%} right, {len(judged)} replies judged", flush=True)

    # Each judged reply: its text, our tokens' character spans in it, and which tokens are judged
    info = {}
    for i in judged:
        t = replies[i]["tokens"]
        text = tok.decode(t)
        ends = [len(tok.decode(t[:j + 1])) for j in range(len(t))]
        starts = [0] + ends[:-1]
        pieces = [tok.decode([x]) for x in t]
        cut = len(t)
        for j in range(len(t) - 1, -1, -1):
            if "####" in tok.decode(t[j:]):
                cut = j
                break
        keep = np.array([j < cut and bool(replies[i]["sampled"][j]) and not any(m in pieces[j] for m in ("```", "<<"))
                         for j in range(len(t))])
        info[i] = (text, starts, ends, pieces, keep)

    deltas = {}  # (teacher, context) -> {reply: delta per our token}
    base = reply_logprobs(model, [(prompts[i], replies[i]["tokens"]) for i in judged])
    for context, template in OUR_PROMPTS.items():
        tp = [prompt_ids(tok, [{"role": "user", "content": template.format(**pool[i // group])}]) for i in judged]
        lp = reply_logprobs(model, [(p, replies[i]["tokens"]) for p, i in zip(tp, judged)])
        deltas[("ours-84M", context)] = {i: q - p for i, p, q in zip(judged, base, lp)}
    del model
    torch.cuda.empty_cache()

    hf_tok = AutoTokenizer.from_pretrained(teacher_path)
    lm = AutoModelForCausalLM.from_pretrained(teacher_path, torch_dtype=torch.bfloat16).cuda().eval()
    name = Path(teacher_path).name
    t0 = time.perf_counter()
    chars = {}
    for i in judged:
        text = info[i][0]
        chars[i] = {c: hf_char_logprobs(lm, hf_tok, template.format(**pool[i // group]), text)
                    for c, template in HF_PROMPTS.items()}
    per_reply_s = (time.perf_counter() - t0) / len(judged)
    for context in ["prose", "answer"]:
        deltas[(name, context)] = {}
        for i in judged:
            _, starts, ends, _, _ = info[i]
            d = chars[i][context] - chars[i][None]
            deltas[(name, context)][i] = np.array([d[a:b].sum() for a, b in zip(starts, ends)])

    result = {"set": "gsm8k", "problems": n_problems, "group": group, "right": int(right[judged].sum()),
              "wrong": int((~right[judged]).sum()), "teacher": teacher_path,
              "teacher_s_per_reply_3_passes": round(per_reply_s, 3)}
    for (teacher, context), by_reply in deltas.items():
        means = {True: [], False: []}
        hits, chance, top = [], [], collections.Counter()
        zs = collections.defaultdict(lambda: ([], []))
        for i in judged:
            text, starts, ends, pieces, keep = info[i]
            d = by_reply[i]
            if keep.sum() < 3:
                continue
            means[bool(right[i])].append(float(d[keep].mean()))
            if d[keep].std() < 1e-6:
                continue
            z = (d - d[keep].mean()) / d[keep].std()
            for j in np.where(keep)[0]:
                zs[pieces[j]][0 if right[i] else 1].append(float(z[j]))
            if right[i]:
                continue
            p = pool[i // group]
            known = numbers(p["question"]) | numbers(p["solution"])
            foreign = np.zeros(len(pieces), bool)
            j = 0
            while j < len(pieces):
                if pieces[j].strip().isdigit():
                    start = j
                    while j < len(pieces) and (pieces[j].strip().isdigit() or pieces[j] in (".", ",")):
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
        common = [s for s, (r, w) in zs.items() if len(r) >= 40 and len(w) >= 40]
        n_wrong = sum(top.values())
        key = f"{teacher}/{context}"
        result[key] = {
            "separation_auroc": round(auroc(means[True], means[False]), 4),
            "argmin_on_foreign": round(float(np.mean(hits)), 4), "argmin_chance": round(float(np.mean(chance)), 4),
            "wrong_with_foreign": len(hits),
            "top_blamed": [(s, round(c / n_wrong, 3)) for s, c in top.most_common(8)],
            "mean_abs_z_right": round(float(np.mean([abs(np.mean(zs[s][0])) for s in common])), 3),
            "mean_abs_z_gap": round(float(np.mean([abs(np.mean(zs[s][1]) - np.mean(zs[s][0])) for s in common])), 3),
            "z_right_wrong": {s: [round(float(np.mean(zs[s][0])), 2), round(float(np.mean(zs[s][1])), 2)]
                              for s in [" (", " /", " *", " +", " -", " result", " total"] if s in zs},
        }
        print(key, json.dumps(result[key]), flush=True)
    print(f"teacher scoring: {per_reply_s:.3f} s per reply (3 passes)", flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
