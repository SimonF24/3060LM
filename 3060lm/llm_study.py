"""
Larger-model checks of two credit-assignment ideas (RESULTS.md, token-level credit), with a GGUF chat model through
llama.cpp. Runs in its own environment (.venv-llama: llama-cpp-python 0.3.4, the AVX2 CUDA build, and the CUDA 12
runtime), so it imports nothing from the training code; GSM8K comes from a JSONL export of the training split
({question, answer, solution}).

1. First pass: `first` samples (T=1.0) for each of `problems` GSM8K training problems, step by step in the model's own
   prose, final answer as '#### n'.
2. Rationalization (STaR) on the problems with no right answer in the first pass, `k` samples per condition:
     control   the plain prompt again
     hint      with "(The correct answer is X.)"
     correct   the question, a failed first-pass attempt, and the answer: "correct the solution"
   A sample counts if its final answer is right, the answer appears as the result of an '=' (or 'is') in the working
   before the final line, and the working doesn't refer to being given the answer; it is checked if, also, every
   explicit 'calculation = n' in the working is right and the answer is the value of one of them (Gemma-2-9B, told
   the answer, writes '30 - 12 - 19 = 59'). Every reply is saved to training_runs/llm_texts_<name>.jsonl.
3. Self-critique: on problems with both right and wrong first-pass answers, delta = the model's log-prob of each answer
   token after the question plus GSM8K's worked solution, minus after the question alone. AUROC of an answer's mean
   delta for right vs wrong, and how often a wrong answer's lowest-z token is a digit of a number in neither the
   question nor the solution (against chance).

Usage: LD_LIBRARY_PATH=<.venv-llama nvidia libs> .venv-llama/bin/python llm_study.py model.gguf data.jsonl
           [--problems=500 --first=3 --k=6 --start=0 --name=llama-3.1-8b]
"""
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

ROOT = Path(__file__).parent.parent
FORMAT = "Solve step by step, then give the final answer on the last line as '#### <number>'."
TEMPLATES = {
    "control": "{question}\n\n" + FORMAT,
    "hint": "{question}\n\n(The correct answer is {answer:g}.)\n\n" + FORMAT,
    "correct": ("Given this question: {question}\n\nA student generated this attempt at a solution:\n{attempt}\n\n"
                "But knowing the answer is {answer:g}, correct the solution. " + FORMAT),
}
GIVEN = re.compile(r"correct answer|answer is given|we are told|given answer|as stated|the answer should be", re.I)


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".").lstrip("0") or "0" for n in re.findall(r"\d[\d,]*\.?\d*", text)}


def final_answer(text: str):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    try:
        return float(m.group(1).replace(",", "")) if m else None
    except ValueError:
        return None


def derived(text: str, answer: float) -> bool:
    """The working before the final line reaches the answer (as a result) without citing it as given."""
    body = text.split("####")[0]
    if GIVEN.search(body):
        return False
    target = f"{answer:g}"
    for m in re.finditer(r"(?:=|\bis\b)\s*\$?\s*(-?[\d,]*\.?\d+)", body):
        if m.group(1).replace(",", "").rstrip(".").rstrip("0").rstrip(".") == target.rstrip("0").rstrip(".") or \
                m.group(1).replace(",", "") == target:
            return True
    return False


EXPR = re.compile(r"(?<![\w.])\(?\d+(?:\.\d+)?\)?(?:\s*[-+*/]\s*\(?\d+(?:\.\d+)?\)?)+")


def arithmetic(text: str) -> tuple[list[float], int]:
    """(values of the explicit calculations in the working, how many 'calculation = n' are wrong). Labels in
    parentheses and a unit word after a number are dropped first, so '30 (goal) - 12 (Monday) = 18' and
    '40 miles / 25 mph = 1.6 hours' are read as calculations."""
    body = text.split("####")[0]
    body = body.replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-").replace("$", "")
    body = re.sub(r"(?<=\d) ?x ?(?=\d)", " * ", body)
    body = re.sub(r"(?<=\d),(?=\d{3})", "", body)
    body = re.sub(r"\([^()\d]*\)", "", body)
    body = re.sub(r"(?<=\d)\s+(?!x\b)[A-Za-z][A-Za-z/]*", "", body)
    values, wrong = [], 0
    for m in EXPR.finditer(body):
        expr = m.group(0)
        if expr.count("(") != expr.count(")"):
            expr = expr.replace("(", "").replace(")", "")
        try:
            value = float(eval(expr, {"__builtins__": {}}))
        except Exception:
            continue
        values.append(value)
        after = re.match(r"\s*=\s*(-?\d+(?:\.\d+)?)", body[m.end():])
        if after and abs(float(after.group(1)) - value) > 0.01 * max(1.0, abs(value)):
            wrong += 1
    return values, wrong


def checked(text: str, answer: float) -> bool:
    """Every 'calculation = n' in the working is right, the answer is the value of one of its calculations, and the
    working doesn't cite the answer as given."""
    values, wrong = arithmetic(text)
    return (not GIVEN.search(text.split("####")[0]) and wrong == 0
            and any(abs(v - answer) <= 1e-4 * max(1.0, abs(answer)) for v in values))


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    values = np.array(pos + neg)
    ranks = values.argsort().argsort().astype(float) + 1
    for v in np.unique(values):
        tie = values == v
        ranks[tie] = ranks[tie].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    model_path, data_path = [a for a in sys.argv[1:] if not a.startswith("--")][:2]
    n, first, k, start = (int(args.get(x, d)) for x, d in [("problems", 500), ("first", 3), ("k", 6), ("start", 0)])
    name = args.get("name", Path(model_path).stem)
    pool = [json.loads(line) for line in open(data_path)][start:start + n]
    # Sampling without per-token logits (logits_all halves generation speed); reloaded with them for step 3
    lm = Llama(model_path, n_gpu_layers=-1, n_ctx=2048, use_mmap=False, verbose=False, seed=0)
    formatter = Jinja2ChatFormatter(template=lm.metadata["tokenizer.chat_template"],
                                    eos_token=lm.detokenize([lm.token_eos()]).decode(errors="ignore"),
                                    bos_token=lm.detokenize([lm.token_bos()]).decode(errors="ignore"))

    def prompt_text(content: str) -> str:
        return formatter(messages=[{"role": "user", "content": content}]).prompt

    def sample(content: str) -> str:
        out = lm.create_completion(prompt_text(content), max_tokens=320, temperature=1.0, top_p=1.0, top_k=0,
                                   min_p=0.0, repeat_penalty=1.0)
        return out["choices"][0]["text"]

    t0 = time.time()
    texts_path = ROOT / f"training_runs/llm_texts_{name}.jsonl"
    if "first_pass" in args:  # reuse the first pass of an earlier run
        saved = [json.loads(line) for line in open(args["first_pass"]) if '"stage": "first"' in line]
        first_pass = [r["texts"] for r in saved][:n]
    else:
        first_pass = [[sample(TEMPLATES["control"].format(question=p["question"])) for _ in range(first)] for p in pool]
    with open(texts_path, "w") as f:
        for p, ts in zip(pool, first_pass):
            f.write(json.dumps({"stage": "first", "question": p["question"], "answer": p["answer"], "texts": ts}) + "\n")
    right = np.array([[final_answer(t) is not None and abs(final_answer(t) - p["answer"]) < 1e-4 for t in ts]
                      for p, ts in zip(pool, first_pass)])
    result = {"model": name, "problems": n, "first": first, "k": k, "accuracy": round(float(right.mean()), 4),
              "first_pass_s": round(time.time() - t0)}
    hard = [(p, next(t for t in ts if final_answer(t) is not None) if any(final_answer(t) is not None for t in ts)
             else ts[0]) for p, ts, r in zip(pool, first_pass, right) if not r.any()]
    result["hard_problems"] = len(hard)
    print(json.dumps(result), flush=True)

    for cond, template in TEMPLATES.items():
        counted = np.zeros((len(hard), k), bool)
        strict = np.zeros((len(hard), k), bool)
        answer_right = 0
        example = None
        for h, (p, attempt) in enumerate(hard):
            for j in range(k):
                text = sample(template.format(question=p["question"], answer=p["answer"], attempt=attempt.strip()))
                a = final_answer(text)
                ok = a is not None and abs(a - p["answer"]) < 1e-4
                answer_right += ok
                if ok and derived(text, p["answer"]):
                    counted[h, j] = True
                strict[h, j] = ok and checked(text, p["answer"])
                if strict[h, j]:
                    example = example or text[:500]
                with open(texts_path, "a") as f:
                    f.write(json.dumps({"stage": cond, "question": p["question"], "answer": p["answer"], "text": text,
                                        "right": bool(ok), "derived": bool(counted[h, j]),
                                        "checked": bool(strict[h, j])}) + "\n")
        result[cond] = {"problems_solved": round(float(counted.any(1).mean()), 4) if hard else None,
                        "samples_counted": round(float(counted.mean()), 4) if hard else None,
                        "problems_solved_checked": round(float(strict.any(1).mean()), 4) if hard else None,
                        "samples_checked": round(float(strict.mean()), 4) if hard else None,
                        "final_answer_right": round(answer_right / max(len(hard) * k, 1), 4)}
        print(cond, json.dumps(result[cond]), "example:", repr(example), flush=True)

    # Self-critique on problems with mixed first-pass results
    def reply_logprobs(prefix: str, reply_tokens: list[int]) -> np.ndarray:
        prefix_tokens = lm.tokenize(prefix.encode(), add_bos=False, special=True)
        lm.reset()
        lm.eval(prefix_tokens + reply_tokens)
        logits = np.array(lm.scores[len(prefix_tokens) - 1:len(prefix_tokens) - 1 + len(reply_tokens)], dtype=np.float64)
        logits -= logits.max(1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        return logp[np.arange(len(reply_tokens)), reply_tokens]

    del lm
    lm = Llama(model_path, n_gpu_layers=-1, n_ctx=2048, use_mmap=False, verbose=False, seed=0, logits_all=True)
    means = {True: [], False: []}
    hits, chance = [], []
    for p, ts, r in zip(pool, first_pass, right):
        if r.all() or not r.any():
            continue
        student = prompt_text(TEMPLATES["control"].format(question=p["question"]))
        teacher = prompt_text(f"{p['question']}\n\nA correct solution, for reference:\n{p['solution']}\n\n" + FORMAT)
        for text, is_right in zip(ts, r):
            reply = lm.tokenize(text.encode(), add_bos=False, special=False)
            pieces = [lm.detokenize([t]).decode(errors="ignore") for t in reply]
            cut = next((j for j in range(len(pieces)) if "####" in "".join(pieces[j:j + 3])), len(pieces))
            if cut < 3 or len(reply) + 600 > 2048:
                continue
            d = reply_logprobs(teacher, reply) - reply_logprobs(student, reply)
            d = d[:cut]
            means[bool(is_right)].append(float(d.mean()))
            if is_right or d.std() < 1e-6:
                continue
            known = numbers(p["question"]) | numbers(p["solution"])
            foreign = np.zeros(cut, bool)
            j = 0
            while j < cut:
                if pieces[j].strip().isdigit():
                    s0 = j
                    while j < cut and (pieces[j].strip().isdigit() or pieces[j] in (".", ",")):
                        j += 1
                    value = "".join(pieces[s0:j]).strip().replace(",", "").rstrip(".").lstrip("0") or "0"
                    foreign[s0:j] = value not in known
                else:
                    j += 1
            if foreign.any():
                hits.append(bool(foreign[int(np.argmin(d))]))
                chance.append(float(foreign.mean()))
    result["self_critique"] = {"right": len(means[True]), "wrong": len(means[False]),
                               "separation_auroc": round(auroc(means[True], means[False]), 4),
                               "argmin_on_foreign": round(float(np.mean(hits)), 4) if hits else None,
                               "argmin_chance": round(float(np.mean(chance)), 4) if chance else None,
                               "wrong_with_foreign": len(hits)}
    result["total_s"] = round(time.time() - t0)
    print("self_critique", json.dumps(result["self_critique"]), flush=True)
    with open(ROOT / "results/llm_study.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
