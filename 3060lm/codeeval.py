"""
Code eval: HumanEval (164 problems) and MBPP's test split (500), pass@1 from greedy replies, the tests run in a
separate Python process.

The model gets a chat message: HumanEval's prompt (signature and docstring) in a code block with "Complete the
following Python function.", or MBPP's task text with its three tests, as in the MBPP paper. The program run is the
first code block of the reply (or, without one, the reply up to its first tool call). For HumanEval, a reply that
doesn't define the function itself is taken as the function's body and appended to the prompt; one that does gets the
prompt's imports in front.

The programs come from the model, so they're untrusted, and they need more of Python than the math tool's sandbox
allows (assert, classes, try, imports of re or collections). Each runs in its own `python -I` process with no
environment, in an empty temporary directory, under memory, CPU-time and file-size limits and a wall-clock timeout,
after a guard that disables the os, shutil and subprocess functions that delete, run or kill things (as HumanEval's
own harness does). That stops accidents, not a determined attacker.

Usage: python codeeval.py ../training_runs/<name>/final.pt [--limit=N]   # appends to results/benchmarks.jsonl
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

import pyarrow.parquet as pq

ROOT = Path(__file__).parent.parent
FILES = {"humaneval": ROOT / "data/raw/humaneval/openai_humaneval/test-00000-of-00001.parquet",
         "mbpp": ROOT / "data/raw/mbpp/full/test-00000-of-00001.parquet"}
TIMEOUT_S = 10
MAX_NEW_TOKENS = 384
GUARD = """
import builtins, os, shutil, subprocess
for _name in ["system", "kill", "killpg", "fork", "forkpty", "remove", "unlink", "rmdir", "removedirs", "rename",
              "renames", "replace", "truncate", "chmod", "chown", "putenv", "execv", "execve", "execvp", "spawnv"]:
    if hasattr(os, _name):
        setattr(os, _name, None)
shutil.rmtree = shutil.move = shutil.chown = None
subprocess.Popen = subprocess.run = subprocess.call = None
builtins.exit = builtins.quit = None
del _name
"""


def load(name: str) -> list[dict]:
    return pq.read_table(FILES[name]).to_pylist()


def message(name: str, row: dict) -> str:
    if name == "humaneval":
        return f"Complete the following Python function.\n```python\n{row['prompt']}```"
    return f"{row['text']}\nYour code should pass these tests:\n" + "\n".join(row["test_list"])


def extract(reply: str) -> str:
    """The first code block of the reply, or without one, the reply up to its first tool call."""
    block = re.search(r"```(?:python|py)?\n(.*?)(?:```|$)", reply, flags=re.S)
    return block.group(1) if block else reply.split("\n>>>")[0]


def program(name: str, row: dict, code: str) -> str:
    if name == "humaneval":
        entry = row["entry_point"]
        if re.search(rf"^def {re.escape(entry)}\s*\(", code, flags=re.M):
            imports = "\n".join(line for line in row["prompt"].splitlines() if line.startswith(("import ", "from ")))
            body = f"{imports}\n{code}"
        else:  # the function's body only
            body = row["prompt"] + code
        return f"{body}\n\n{row['test']}\ncheck({entry})\n"
    return "\n".join([code, row.get("test_setup_code") or "", *row["test_list"]]) + "\n"


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def passes(source: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            done = subprocess.run([sys.executable, "-I", "-c", GUARD + "\n" + source], cwd=tmp, env={},
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=TIMEOUT_S, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def evaluate_code(model, tokenizer, name: str, limit: int = 0) -> dict:
    from chat import generate, prompt_ids
    rows = load(name)[:limit or None]
    prompts = [prompt_ids(tokenizer, [{"role": "user", "content": message(name, r)}]) for r in rows]
    replies = [tokenizer.decode(r) for r in generate(model, prompts, MAX_NEW_TOKENS, tokenizer=tokenizer)]
    sources = [program(name, r, extract(reply)) for r, reply in zip(rows, replies)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(passes, sources))
    n = len(rows)
    rate = sum(results) / n
    return {"pass@1": round(rate, 4), "std_err": round(math.sqrt(rate * (1 - rate) / n), 4), "n": n,
            "code_block": round(sum("```" in r for r in replies) / n, 4),
            "examples": [{"task": message(name, r)[:300], "reply": reply, "passed": ok}
                         for r, reply, ok in list(zip(rows, replies, results))[:5]]}


if __name__ == "__main__":
    from chat import model_tokenizer
    from evaluate import load_model
    limit = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--limit=")), 0))
    for checkpoint in [a for a in sys.argv[1:] if not a.startswith("--")]:
        model = load_model(checkpoint)
        tokenizer = model_tokenizer(model)
        result = {"checkpoint": str(Path(checkpoint).resolve().relative_to(ROOT))}
        t0 = time.perf_counter()
        for name in FILES:
            scores = evaluate_code(model, tokenizer, name, limit)
            print(name, json.dumps({k: v for k, v in scores.items() if k != "examples"}), flush=True)
            for example in scores["examples"][:2]:
                print(json.dumps(example)[:1500], flush=True)
            result[name] = {k: v for k, v in scores.items() if k != "examples"}
        result["eval_s"] = round(time.perf_counter() - t0)
        if not limit:
            with open(ROOT / "results/benchmarks.jsonl", "a") as f:
                f.write(json.dumps(result) + "\n")
