"""
SFT data from a larger model's fixes of our model's wrong replies (gemma_fix_study.py; RESULTS.md, token-level credit).

Inputs: the wrong replies (gemma_fix_study.py real --out=...) and the fixes (gemma_fix_study.py fix --bugs=...). A fix
is kept if its program runs to the right answer, it changes at most `max_lines` lines of ours, and it doesn't
hard-code (rationalize_study.hard_coded). Each kept fix becomes our reply format with the program re-run:
'```python\\n<fixed>```\\n>>> f()\\n<output>\\n#### <output>'. Two message sets, from the same fixes:

  <out>          plain prompt: question -> the fixed reply (a correction round: our own lines, Gemma's fix)
  <out>-rework   question + our wrong reply + the correct answer -> the fixed reply (teaches reworking an attempt)

Both are logged to results/relabel.jsonl with the minutes of generating the wrong replies plus Gemma's (model load
included), so budget.py counts them in any lineage that trains on either.

Usage: python correction_data.py --bugs=../training_runs/fix_pool_r2.jsonl --fixes=../training_runs/fix_texts_<name>.jsonl
           --out=fix-r2 [--max_lines=2]
"""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parent.parent
REWORK = "{question}\n\nMy attempt:\n{attempt}\n\nThe correct answer is {answer:g}. Find the mistake and fix the program."


def reply(code: str, function: str, output: str) -> str:
    return f"```python\n{code}```\n>>> {function}()\n{output}\n#### {output}"


def main():
    from pytool import PythonTool
    from rationalize_study import hard_coded
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    out, max_lines = args["out"], int(args.get("max_lines", 2))
    run = PythonTool()
    plain, rework, stats = [], [], {"fixes": 0, "right": 0, "small": 0, "hard_coded": 0, "kept": 0}
    for line in open(args["fixes"]):
        r = json.loads(line)
        stats["fixes"] += 1
        if not r["right"]:
            continue
        stats["right"] += 1
        if len(r["changed"]) > max_lines:
            continue
        stats["small"] += 1
        fixed = re.search(r"```(?:python)?\n(.*?)```", r["reply"], re.S).group(1)
        if not fixed.endswith("\n"):
            fixed += "\n"
        output = run(fixed, r["function"]).strip()
        text = reply(fixed, r["function"], output)
        if hard_coded(text, r["question"], r["answer"]):
            stats["hard_coded"] += 1
            continue
        attempt = reply(r["code"] if r["code"].endswith("\n") else r["code"] + "\n", r["function"], r["wrong"])
        plain.append({"messages": [{"role": "user", "content": r["question"]},
                                   {"role": "assistant", "content": text}], "gold": r["answer"], "source": "gemma_fix"})
        rework.append({"messages": [{"role": "user", "content": REWORK.format(
            question=r["question"], attempt=attempt, answer=r["answer"])},
            {"role": "assistant", "content": text}], "gold": r["answer"], "source": "gemma_fix"})
        stats["kept"] += 1
    minutes = sum(float(Path(p + ".minutes").read_text()) for p in [args["bugs"], args["fixes"]])
    for name, rows in [(out, plain), (f"{out}-rework", rework)]:
        with open(ROOT / "data/qa" / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        with open(ROOT / "results/relabel.jsonl", "a") as f:
            f.write(json.dumps({"out": name, "kind": "gemma-2-9b fix of our wrong replies", "bugs": args["bugs"],
                                "fixes": args["fixes"], "max_lines": max_lines, "kept": len(rows), "summary": stats,
                                "minutes": round(minutes, 1)}) + "\n")
    print(json.dumps(stats), f"{minutes:.1f} min (wrong replies + Gemma)", flush=True)


if __name__ == "__main__":
    main()
