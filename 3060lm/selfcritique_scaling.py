"""
Does a model's self-judged token credit improve with scale? (RESULTS.md, token-level credit.) Each SmolLM2 base model
answers math problems in its own format (few-shot prose, GSM8K-style, "#### answer"), 16 samples each at T=1.0, then
judges its own answers: delta = its log-prob of each answer token after the prompt plus a correct reference solution,
minus after the prompt alone. Problems: GSM8K training problems (reference: the worked solution) and SVAMP training
problems (reference: the equation and its value), which keep the smaller models off the floor.

On answers in groups with both right and wrong samples (the ones RL trains on), per model: AUROC of an answer's mean
delta for right vs wrong; how often a wrong answer's most-blamed token (lowest z) is a digit of a number in neither the
question nor the reference (against chance); the top-blamed tokens; and over common tokens, mean |z| in right answers
(a bias of the judge) against mean |z right - z wrong| (outcome signal).

Usage: python selfcritique_scaling.py [--problems=200 --group=16 --models=135M,360M,1.7B --batch=N]
"""
import collections
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from credit_study import auroc, numbers

ROOT = Path(__file__).parent.parent
PATHS = {"135M": "HuggingFaceTB/SmolLM2-135M", "360M": str(ROOT / "data/teachers/SmolLM2-360M"),
         "1.7B": str(ROOT / "data/teachers/SmolLM2-1.7B")}


def clean_gsm8k(solution: str) -> str:
    return re.sub(r"<<[^>]*>>", "", solution).strip()


def problems(n: int) -> tuple[str, list[dict]]:
    gsm = pq.read_table(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").to_pylist()
    shots = "".join(f"Question: {r['question']}\nAnswer: {clean_gsm8k(r['answer'])}\n\n" for r in gsm[:4])
    items = []
    for r in gsm[1000:1000 + n]:
        solution = clean_gsm8k(r["answer"])
        items.append({"set": "gsm8k", "question": r["question"], "reference": solution,
                      "answer": float(solution.rsplit("####", 1)[1].replace(",", "").strip())})
    num = lambda x: f"{float(x):g}"
    for r in pq.read_table(ROOT / "data/raw/svamp/data/train-00000-of-00001.parquet").to_pylist()[:n]:
        equation = re.sub(r"\d+\.\d+", lambda m: num(m.group()), r["Equation"]).replace("( ", "(").replace(" )", ")")
        items.append({"set": "svamp", "question": r["Body"].rstrip(" .") + ". " + r["Question"],
                      "reference": f"{equation} = {num(r['Answer'])}\n#### {num(r['Answer'])}", "answer": float(r["Answer"])})
    return shots, items


def extract(text: str):
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        found = re.findall(r"-?[\d,]*\.?\d+", text)
        if not found:
            return None
        m_text = found[-1]
    else:
        m_text = m.group(1)
    try:
        return float(m_text.replace(",", ""))
    except ValueError:
        return None


def truncate(text: str) -> str:
    """The answer up to the end of its '#### x' line, or up to the next question."""
    text = text.split("\nQuestion:")[0]
    m = re.search(r"####[^\n]*", text)
    return text[:m.end()] if m else text.rstrip()


@torch.no_grad()
def sample(lm, tok, prompts: list[str], group: int, batch: int, max_new: int = 200) -> list[str]:
    tok.padding_side = "left"
    out = []
    for b in range(0, len(prompts), batch // group):
        chunk = prompts[b:b + batch // group]
        enc = tok(chunk, return_tensors="pt", padding=True).to("cuda")
        gen = lm.generate(**enc, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=max_new,
                          num_return_sequences=group, pad_token_id=tok.pad_token_id, stop_strings=["\nQuestion:"],
                          tokenizer=tok)
        out += [truncate(t) for t in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return out


@torch.no_grad()
def answer_logprobs(lm, pairs: list[tuple[list[int], list[int]]], max_tokens: int = 8192) -> list[np.ndarray]:
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = [None] * len(pairs)
    b = 0
    while b < len(order):
        e = b + 1
        while e < len(order) and (e - b + 1) * (len(pairs[order[e]][0]) + len(pairs[order[e]][1])) <= max_tokens:
            e += 1
        rows = order[b:e]
        width = max(len(pairs[i][0]) + len(pairs[i][1]) for i in rows)
        x = torch.zeros((len(rows), width), dtype=torch.long)
        for r, i in enumerate(rows):
            x[r, :len(pairs[i][0]) + len(pairs[i][1])] = torch.tensor(pairs[i][0] + pairs[i][1])
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = lm(x[:, :-1]).logits.float()
        logp = -F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(rows), -1)
        for r, i in enumerate(rows):
            start = len(pairs[i][0]) - 1
            out[i] = logp[r, start:start + len(pairs[i][1])].cpu().numpy()
        b = e
    return out


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    n, group = int(args.get("problems", 200)), int(args.get("group", 16))
    shots, items = problems(n)
    for size in args.get("models", "135M,360M,1.7B").split(","):
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(PATHS[size])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        lm = AutoModelForCausalLM.from_pretrained(PATHS[size], dtype=torch.bfloat16).cuda().eval()
        torch.manual_seed(0)
        prompts = [shots + f"Question: {it['question']}\nAnswer:" for it in items]
        answers = sample(lm, tok, prompts, group, batch=int(args.get("batch", 256 if size != "1.7B" else 32)))
        right = np.array([(a := extract(text)) is not None and abs(a - items[i // group]["answer"]) < 1e-4
                          for i, text in enumerate(answers)])
        grid = right.reshape(len(items), group)
        mixed = np.repeat(grid.std(1) > 0, group)
        judged = [i for i in range(len(answers)) if mixed[i] and answers[i].strip()]
        result = {"model": f"SmolLM2-{size}", "problems": len(items), "group": group,
                  "accuracy": {s: round(float(grid[[it["set"] == s for it in items]].mean()), 4) for s in ["gsm8k", "svamp"]},
                  "mixed_groups": {s: int(sum((grid[k].std() > 0) for k, it in enumerate(items) if it["set"] == s))
                                   for s in ["gsm8k", "svamp"]},
                  "judged_right": int(right[judged].sum()), "judged_wrong": int((~right[judged]).sum())}
        # Both prompts end in "Answer:"; the answer's tokens are the same ids after either
        student, teacher, ids = [], [], {}
        for i in judged:
            it = items[i // group]
            ids[i] = tok(" " + answers[i].lstrip(), add_special_tokens=False).input_ids
            student.append((tok(prompts[i // group], add_special_tokens=False).input_ids, ids[i]))
            teacher.append((tok(shots + f"Question: {it['question']}\nA correct solution, for reference:\n"
                                f"{it['reference']}\n\nAnswer:", add_special_tokens=False).input_ids, ids[i]))
        p, q = answer_logprobs(lm, student), answer_logprobs(lm, teacher)
        means = {True: [], False: []}
        hits, chance, top = [], [], collections.Counter()
        zs = collections.defaultdict(lambda: ([], []))
        for i, pp, qq in zip(judged, p, q):
            t = ids[i]
            pieces = [tok.decode([x]) for x in t]
            cut = len(t)
            for j in range(len(t) - 1, -1, -1):
                if "####" in tok.decode(t[j:]):
                    cut = j
                    break
            keep = np.arange(len(t)) < cut
            if keep.sum() < 3:
                continue
            d = qq - pp
            means[bool(right[i])].append(float(d[keep].mean()))
            if d[keep].std() < 1e-6:
                continue
            z = (d - d[keep].mean()) / d[keep].std()
            for j in np.where(keep)[0]:
                zs[pieces[j]][0 if right[i] else 1].append(float(z[j]))
            if right[i]:
                continue
            it = items[i // group]
            known = numbers(it["question"]) | numbers(it["reference"])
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
        common = [s for s, (r, w) in zs.items() if len(r) >= 40 and len(w) >= 40]
        result.update({
            "separation_auroc": round(auroc(means[True], means[False]), 4),
            "argmin_on_foreign": round(float(np.mean(hits)), 4) if hits else None,
            "argmin_chance": round(float(np.mean(chance)), 4) if chance else None, "wrong_with_foreign": len(hits),
            "top_blamed": [(s, round(c / max(sum(top.values()), 1), 3)) for s, c in top.most_common(8)],
            "common_tokens": len(common),
            "mean_abs_z_right": round(float(np.mean([abs(np.mean(zs[s][0])) for s in common])), 3) if common else None,
            "mean_abs_z_gap": round(float(np.mean([abs(np.mean(zs[s][1]) - np.mean(zs[s][0])) for s in common])), 3)
            if common else None,
            "seconds": round(time.perf_counter() - t0),
        })
        print(json.dumps(result), flush=True)
        print("  example wrong answer:", repr(answers[next(i for i in judged if not right[i])][:300]), flush=True)
        with open(ROOT / "results/selfcritique_scaling.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
        del lm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
