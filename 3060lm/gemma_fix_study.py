"""
Edit-based credit (RESULTS.md, token-level credit): can a larger model told the answer find and fix a planted bug in
our model's program? If it can, the diff between our reply and its fix gives per-token credit with a replacement:
where the reply went wrong and what to write instead.

  make  (main environment) our model's correct replies to GSM8K training problems get one planted bug each (number,
        operator or variable, planted_bug_study.plant: the program's output changes); saved as JSONL
  fix   (.venv-llama) a GGUF chat model sees the question, the buggy program with its output, and the correct answer,
        and writes the corrected program. Per bug kind: share whose fix runs to the right answer; share whose changed
        lines include the planted line, and where the first changed line is the planted one; share that restore the
        original line exactly; lines changed per fix

  real  (main environment) our model's own wrong replies instead: a program that runs, with output not the answer
        (kind "real", no planted line); fix then reports how many lines a verified fix changes, and fixes that
        hard-code the answer (a literal of it that isn't in the question)

Usage: python gemma_fix_study.py real [checkpoint] [--problems=300 --group=4 --start=3000]
       python gemma_fix_study.py make [checkpoint] [--problems=64 --group=16 --per_kind=60]
       LD_LIBRARY_PATH=... .venv-llama/bin/python gemma_fix_study.py fix model.gguf [--name=gemma-2-9b-it]
"""
import difflib
import json
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).parent.parent
BUGS = ROOT / "training_runs/planted_bugs.jsonl"
PROGRAM = re.compile(r"```python\n(.*?)```\n>>> ([A-Za-z_]\w*)\(\)\n", re.S)
PROMPT = ("Here is a math word problem and a student's Python solution. The program has a bug: it prints {wrong}, but "
          "the correct answer is {answer:g}.\n\nProblem: {question}\n\n```python\n{code}```\n\nFind the bug and fix it "
          "with the smallest change you can. Reply with the complete corrected program in one ```python block, "
          "keeping the function name and every line that is right.")


def make(args, checkpoint):
    import torch
    from chat import generate, model_tokenizer, prompt_ids
    from evaluate import load_model
    from mc_credit_study import program_right
    from planted_bug_study import plant
    from rl import reward, train_problems
    n_problems, group, per_kind = (int(args.get(x, d)) for x, d in [("problems", 64), ("group", 16), ("per_kind", 60)])
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    pool = train_problems()[1000:1000 + n_problems]
    prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _ in pool for _ in range(group)]
    torch.manual_seed(3)
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    right = [i for i, r in enumerate(replies) if r["ended"] and reward(tok.decode(r["tokens"]), pool[i // group][1])]
    rng = random.Random(0)
    rng.shuffle(right)
    seen, out = set(), []
    for kind in ["number", "operator", "variable"]:
        count = 0
        for i in right:
            if count >= per_kind:
                break
            if (kind, i // group) in seen:  # one bug of each kind per problem
                continue
            original = tok.decode(replies[i]["tokens"])
            if not program_right(original, pool[i // group][1]):  # the final answer can be right with a wrong program
                continue
            planted = plant(original, kind, rng)
            if planted is None:
                continue
            m_o, m_p = PROGRAM.search(original), PROGRAM.search(planted[0])
            lines_o, lines_p = m_o.group(1).split("\n"), m_p.group(1).split("\n")
            changed = [j for j, (a, b) in enumerate(zip(lines_o, lines_p)) if a != b]
            if len(changed) != 1:
                continue
            wrong = planted[0].rsplit("####", 1)[1].strip()
            seen.add((kind, i // group))
            out.append({"kind": kind, "question": pool[i // group][0], "answer": pool[i // group][1],
                        "code": m_p.group(1), "function": m_p.group(2), "original_code": m_o.group(1),
                        "line": changed[0], "wrong": wrong})
            count += 1
    with open(BUGS, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    print({k: sum(r["kind"] == k for r in out) for k in ["number", "operator", "variable"]}, "bugs ->", BUGS)


def real(args, checkpoint):
    import torch
    from chat import generate, model_tokenizer, prompt_ids
    from evaluate import load_model
    from pytool import PythonTool
    from rl import train_problems
    run = PythonTool()
    n, group, start = (int(args.get(x, d)) for x, d in [("problems", 300), ("group", 4), ("start", 3000)])
    t0 = time.time()
    model = load_model(checkpoint)
    tok = model_tokenizer(model)
    pool = train_problems()[start:start + n]
    prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _ in pool for _ in range(group)]
    torch.manual_seed(6)
    replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
    out, used = [], set()
    for i, r in enumerate(replies):
        q, a = pool[i // group]
        m = PROGRAM.search(tok.decode(r["tokens"]))
        if q in used or not r["ended"] or not m:
            continue
        try:
            value = float(run(m.group(1), m.group(2)).strip().replace(",", ""))
        except ValueError:
            continue
        if abs(value - a) < 1e-4:
            continue
        used.add(q)  # one wrong reply per problem
        out.append({"kind": "real", "question": q, "answer": a, "code": m.group(1), "function": m.group(2),
                    "original_code": "", "line": -1, "wrong": f"{value:g}"})
    path = Path(args.get("out", ROOT / "training_runs/real_bugs.jsonl"))
    with open(path, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    minutes = round((time.time() - t0) / 60, 2)
    Path(str(path) + ".minutes").write_text(str(minutes))
    print(len(out), "wrong replies with a running program, from", n, "problems,", minutes, "min")


def numbers(text: str) -> set[str]:
    return {f"{float(x.replace(',', '')):g}" for x in re.findall(r"\d[\d,]*\.?\d*", text) if x.replace(",", "").rstrip(".")}


def fix(args, model_path):
    import numpy as np
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    from pytool import PythonTool
    run = PythonTool()
    name = args.get("name", Path(model_path).stem)
    bugs = [json.loads(line) for line in open(args.get("bugs", BUGS))][:int(args.get("limit", 10**9))]
    t_load = time.time()
    lm = Llama(model_path, n_gpu_layers=-1, n_ctx=2048, use_mmap=False, verbose=False, seed=0)
    load_s = time.time() - t_load
    fmt = Jinja2ChatFormatter(template=lm.metadata["tokenizer.chat_template"],
                              eos_token=lm.detokenize([lm.token_eos()]).decode(errors="ignore"),
                              bos_token=lm.detokenize([lm.token_bos()]).decode(errors="ignore"))
    rows = {k: [] for k in ["number", "operator", "variable", "real"]}
    t0 = time.time()
    texts = open(ROOT / f"training_runs/fix_texts_{name}.jsonl", "w")
    for b in bugs:
        prompt = fmt(messages=[{"role": "user", "content": PROMPT.format(
            wrong=b["wrong"], answer=b["answer"], question=b["question"], code=b["code"])}]).prompt
        text = lm.create_completion(prompt, max_tokens=400, temperature=0.0, repeat_penalty=1.0)["choices"][0]["text"]
        m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
        fixed = m.group(1) if m else ""
        try:
            out = float(run(fixed, b["function"]).strip().replace(",", "")) if fixed else None
        except ValueError:
            out = None
        right = out is not None and abs(out - b["answer"]) < 1e-4
        before, after = b["code"].rstrip("\n").split("\n"), fixed.rstrip("\n").split("\n")
        changed = set()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [l.rstrip() for l in before],
                                                          [l.rstrip() for l in after]).get_opcodes():
            if op != "equal":
                changed |= set(range(i1, max(i2, i1 + 1)))
        hard_coded = f"{b['answer']:g}" in numbers(fixed) and f"{b['answer']:g}" not in numbers(b["question"])
        orig_line = b["original_code"].split("\n")[b["line"]].strip()
        restored = any(l.strip() == orig_line for l in after) and b["code"].split("\n")[b["line"]].strip() not in \
            [l.strip() for l in after]
        rows[b["kind"]].append((right, b["line"] in changed, bool(changed) and min(changed) == b["line"], restored,
                                len(changed), right and b["line"] in changed and len(changed) <= 2,
                                right and not hard_coded, right and not hard_coded and len(changed) <= 1,
                                right and not hard_coded and len(changed) <= 2, len(before)))
        texts.write(json.dumps({**b, "reply": text, "right": right, "changed": sorted(changed)}) + "\n")
    Path(str(ROOT / f"training_runs/fix_texts_{name}.jsonl") + ".minutes").write_text(str(round((time.time() - t0) / 60 + load_s / 60, 2)))
    result = {"study": "gemma_fix", "bugs_file": Path(args.get("bugs", BUGS)).name, "model": name, "bugs": len(bugs), "seconds": round(time.time() - t0)}
    for kind, r in rows.items():
        if not r:
            continue
        a = np.array(r, dtype=float)
        result[kind] = {"n": len(r), "fix_right": round(a[:, 0].mean(), 3), "edits_planted_line": round(a[:, 1].mean(), 3),
                        "first_change_is_planted": round(a[:, 2].mean(), 3), "restores_original": round(a[:, 3].mean(), 3),
                        "lines_changed": round(a[:, 4].mean(), 2), "right_minimal_on_line": round(a[:, 5].mean(), 3),
                        "right_not_hard_coded": round(a[:, 6].mean(), 3), "right_one_line": round(a[:, 7].mean(), 3),
                        "right_two_lines": round(a[:, 8].mean(), 3), "program_lines": round(a[:, 9].mean(), 1),
                        "lines_changed_when_right": round(float(a[a[:, 6] > 0, 4].mean()), 2) if (a[:, 6] > 0).any() else None}
        print(kind, json.dumps(result[kind]), flush=True)
    with open(ROOT / "results/credit_study.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[2:] if "=" in a)
    rest = [a for a in sys.argv[2:] if not a.startswith("--")]
    if sys.argv[1] == "real":
        real(args, rest[0] if rest else str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    elif sys.argv[1] == "make":
        make(args, rest[0] if rest else str(ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"))
    else:
        fix(args, rest[0])
