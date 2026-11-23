"""
Code output prediction: short generated Python programs, each with exactly what it prints, for RL with an exact
reward (the model reads the program and writes '#### <output>') and a held-out eval.

A program is built from random statements over a small set of typed variables (ints, lists of ints, strings): arithmetic,
conditionals, for and while loops, list and string methods, comprehensions, dictionary counting and small functions,
ending in one print. It's run to get its output, and kept only if it runs without error, prints one short line and
finishes quickly. Difficulty is the number of statements (2-8), drawn evenly, so the reward rarely sits at 0 or 1 for
a whole step.

Programs come from these templates, not from a dataset or the model, so they're run in worker processes with a time
limit but without the math tool's sandbox.

Usage: python codegen.py [--train=200000 --eval=1000 --sft=50000]
           # writes data/code/output_{train,eval}.jsonl and output_sft.jsonl (SFT conversations with traces, from a
           # separate set of programs; prepare_sft.py --messages takes it from data/qa, so it's linked there)
       python codegen.py --show=5                         # prints a few examples
       python codegen.py --eval_checkpoint=../training_runs/<name>/final.pt   # greedy accuracy on the eval set
"""
import io
import json
from contextlib import redirect_stdout
from multiprocessing import Pool
from pathlib import Path
import random
import signal
import sys

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data/code"
WORDS = ["cat", "dog", "sun", "tree", "book", "lamp", "fish", "bird", "rain", "star", "moon", "cake", "door", "leaf",
         "ship", "road", "frog", "milk", "gold", "wind"]
NAMES = {"int": ["a", "b", "c", "n", "x", "y", "total", "count"], "list": ["nums", "items", "values", "data"],
         "str": ["s", "word", "text", "name"]}
MAX_OUTPUT_CHARS = 40
TIME_LIMIT_S = 0.2


class Program:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.lines = []
        self.vars = {"int": [], "list": [], "str": []}

    def new(self, kind: str) -> str:
        free = [v for v in NAMES[kind] if v not in self.vars[kind]]
        name = self.rng.choice(free) if free else self.rng.choice(self.vars[kind])
        if name not in self.vars[kind]:
            self.vars[kind].append(name)
        return name

    def get(self, kind: str) -> str:
        if not self.vars[kind]:
            self.define(kind)
        return self.rng.choice(self.vars[kind])

    def define(self, kind: str):
        r = self.rng
        if kind == "int":
            value = str(r.randint(0, 20))
        elif kind == "list":
            value = str([r.randint(0, 9) for _ in range(r.randint(3, 6))])
        else:
            value = repr(r.choice(WORDS))
        self.lines.append(f"{self.new(kind)} = {value}")

    def int_expr(self) -> str:
        r = self.rng
        choice = r.randrange(6)
        if choice == 0 or not (self.vars["list"] or self.vars["str"]):
            op = r.choice(["+", "-", "*", "//", "%"])
            right = self.get("int") if r.random() < 0.5 else str(r.randint(1, 9))
            if op in ("//", "%"):
                right = str(r.randint(2, 9))  # a variable could be 0
            return f"{self.get('int')} {op} {right}"
        if choice == 1 and self.vars["list"]:
            return f"{r.choice(['sum', 'len', 'max', 'min'])}({self.get('list')})"
        if choice == 2 and self.vars["list"]:
            lst = self.get("list")
            return f"{lst}[{r.choice(['0', '-1', '1'])}]"
        if choice == 3 and self.vars["str"]:
            return f"len({self.get('str')})"
        if choice == 4 and self.vars["list"]:
            return f"{self.get('list')}.count({r.randint(0, 9)})"
        return f"{self.get('int')} + {r.randint(1, 9)}"

    def statement(self):
        r = self.rng
        kind = r.choices(["int", "list", "str", "if", "for", "while", "comp", "dict", "func"],
                         weights=[4, 3, 2, 2, 3, 1, 1, 1, 1])[0]
        if kind == "int":
            if self.vars["int"] and r.random() < 0.4:
                self.lines.append(f"{self.get('int')} {r.choice(['+=', '-=', '*='])} {r.randint(1, 5)}")
            else:
                expr = self.int_expr()
                self.lines.append(f"{self.new('int')} = {expr}")
        elif kind == "list":
            lst = self.get("list")
            choice = r.randrange(5)
            if choice == 0:
                self.lines.append(f"{lst}.append({self.get('int') if self.vars['int'] else r.randint(0, 9)})")
            elif choice == 1:
                self.lines.append(f"{lst}.reverse()")
            elif choice == 2:
                self.lines.append(f"{lst} = sorted({lst}{', reverse=True' if r.random() < 0.3 else ''})")
            elif choice == 3:
                self.lines.append(f"{lst} = {lst}[{r.randint(0, 2)}:{r.choice(['', str(r.randint(3, 5))])}]")
            else:
                self.lines.append(f"{lst}.insert(0, {r.randint(0, 9)})")
        elif kind == "str":
            s = self.get("str")
            choice = r.randrange(5)
            if choice == 0:
                self.lines.append(f"{s} = {s}.upper()")
            elif choice == 1:
                self.lines.append(f"{s} = {s}[::-1]")
            elif choice == 2:
                self.lines.append(f"{s} = {s} + {r.choice(WORDS)!r}")
            elif choice == 3:
                self.lines.append(f"{s} = {s}.replace({r.choice('aeiost')!r}, {r.choice(['', '-', 'x'])!r})")
            else:
                self.lines.append(f"{s} = {s}[{r.randint(0, 2)}:{r.randint(3, 5)}]")
        elif kind == "if":
            a, op = self.get("int"), r.choice([">", "<", "==", ">=", "%2 =="])
            cond = f"{a} % 2 == {r.randint(0, 1)}" if op == "%2 ==" else f"{a} {op} {r.randint(0, 15)}"
            target = self.get("int")
            self.lines.append(f"if {cond}:")
            self.lines.append(f"    {target} = {self.int_expr()}")
            if r.random() < 0.6:
                self.lines.append("else:")
                self.lines.append(f"    {target} = {self.int_expr()}")
        elif kind == "for":
            acc = self.new("int")
            self.lines.append(f"{acc} = {r.randint(0, 3)}")
            if self.vars["list"] and r.random() < 0.6:
                lst = self.get("list")
                body = r.choice([f"{acc} += v", f"{acc} = {acc} + v * {r.randint(1, 3)}",
                                 f"if v > {r.randint(1, 6)}:\n        {acc} += 1"])
                self.lines.append(f"for v in {lst}:")
            else:
                body = r.choice([f"{acc} += i", f"{acc} = {acc} * 2 - i", f"if i % 2 == 0:\n        {acc} += i"])
                self.lines.append(f"for i in range({r.randint(1, 6)}):")
            self.lines.append(f"    {body}")
        elif kind == "while":
            acc = self.new("int")
            self.lines.append(f"{acc} = {r.randint(20, 60)}")
            self.lines.append(f"while {acc} > {r.randint(0, 10)}:")
            self.lines.append(f"    {acc} = {acc} {r.choice(['//', '-'])} {r.randint(2, 7)}")
        elif kind == "comp":
            lst = self.get("list")
            expr = r.choice(["v * 2", "v + 1", "v * v", "v - 1"])
            cond = r.choice(["", f" if v > {r.randint(0, 5)}", " if v % 2 == 0"])
            self.lines.append(f"{self.new('list')} = [{expr} for v in {lst}{cond}]")
        elif kind == "dict":
            lst = self.get("list")
            key = r.randint(0, 9)
            self.lines.append("counts = {}")
            self.lines.append(f"for v in {lst}:")
            self.lines.append("    counts[v] = counts.get(v, 0) + 1")
            self.lines.append(f"{self.new('int')} = counts.get({key}, 0)")
        else:
            op = r.choice(["x * 2 + 1", "x - 3", "x * x", "x // 2", "x % 3"])
            self.lines.append(f"def f(x):\n    return {op}")
            self.lines.append(f"{self.new('int')} = f({self.get('int')})")

    def finish(self) -> str:
        kinds = [k for k in self.vars if self.vars[k]]
        self.lines.append(f"print({self.get(self.rng.choice(kinds))})")
        return "\n".join(self.lines)


def _timeout(signum, frame):
    raise TimeoutError


def run(code: str) -> str | None:
    """The program's output, or None if it fails, runs too long or prints anything but one short line."""
    out = io.StringIO()
    signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT_S)
    try:
        with redirect_stdout(out):
            exec(code, {})
    except BaseException:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    text = out.getvalue()
    if text.count("\n") != 1 or len(text) > MAX_OUTPUT_CHARS + 1:
        return None
    return text.strip()


MAX_TRACE_LINES = 30


def trace(code: str) -> list[str] | None:
    """
    The program's variable changes in execution order, as 'name = value' lines (a loop's changes repeat for every
    pass): a worked solution for SFT demonstrations. None if it runs past MAX_TRACE_LINES.
    """
    import copy
    lines, previous = [], {}

    def record(namespace: dict):
        for name, value in namespace.items():
            if name.startswith("__") or callable(value):
                continue
            if name not in previous or previous[name] != value:
                lines.append(f"{name} = {value!r}")
                previous[name] = copy.deepcopy(value)

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<program>" or frame.f_code.co_name != "<module>":
            return None  # only the program's own top level, not f's body
        if event == "line":
            record(frame.f_globals)
        return tracer

    namespace = {}
    sys.settrace(tracer)
    try:
        with redirect_stdout(io.StringIO()):
            exec(compile(code, "<program>", "exec"), namespace)
    finally:
        sys.settrace(None)
    return lines if len(lines) <= MAX_TRACE_LINES else None


def make(seed: int) -> dict | None:
    rng = random.Random(seed)
    program = Program(rng)
    steps = rng.randint(2, 8)
    for _ in range(steps):
        program.statement()
    code = program.finish()
    output = run(code)
    if output is None:
        return None
    return {"code": code, "output": output, "steps": steps, "trace": trace(code)}


def demonstration(row: dict) -> dict | None:
    """An SFT conversation: the program, then its trace and the output, or None without a trace."""
    if row["trace"] is None:
        return None
    reply = "\n".join(row["trace"]) + f"\n#### {row['output']}"
    return {"messages": [{"role": "user", "content": message(row["code"])}, {"role": "assistant", "content": reply}]}


def message(code: str) -> str:
    return f"What does this Python program print? Reply with #### followed by the exact output.\n```python\n{code}\n```"


def normalize(text: str) -> str:
    return "".join(text.split())


def load(split: str) -> list[tuple[str, str]]:
    """(message, output) pairs from data/code/output_<split>.jsonl."""
    with open(OUT / f"output_{split}.jsonl") as f:
        return [(message(r["code"]), r["output"]) for r in map(json.loads, f)]


def reward(reply: str, output: str) -> float:
    """1 for the exact output after '####' (ignoring whitespace), 0 otherwise, and 0 for a reply that runs code with
    the Python tool, which would only need to copy the program."""
    if "\n>>> " in reply or reply.startswith(">>> "):
        return 0.0
    answer = reply.rsplit("####", 1)[1] if "####" in reply else None
    return float(answer is not None and normalize(answer) == normalize(output))


def evaluate_output(model, tokenizer, limit: int = 0, max_new_tokens: int = 256) -> dict:
    """Greedy replies to the held-out programs."""
    from chat import generate, prompt_ids
    problems = load("eval")[:limit or None]
    prompts = [prompt_ids(tokenizer, [{"role": "user", "content": m}]) for m, _ in problems]
    replies = [tokenizer.decode(r) for r in generate(model, prompts, max_new_tokens, tokenizer=tokenizer)]
    n = len(problems)
    correct = sum(reward(r, out) for r, (_, out) in zip(replies, problems))
    return {"accuracy": round(correct / n, 4), "formatted": round(sum("####" in r for r in replies) / n, 4),
            "tool_use": round(sum("\n>>> " in r for r in replies) / n, 4), "n": n,
            "examples": [{"program": m, "output": out, "reply": r} for (m, out), r in list(zip(problems, replies))[:5]]}


def build(n: int, start: int, exclude: set[str] = frozenset()) -> list[dict]:
    rows, seen, seed = [], set(exclude), start
    with Pool(6) as pool:
        while len(rows) < n:
            for row in pool.map(make, range(seed, seed + 10_000), chunksize=200):
                if row and row["code"] not in seen:
                    seen.add(row["code"])
                    rows.append(row)
            seed += 10_000
    return rows[:n]


if __name__ == "__main__":
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:])
    if "eval_checkpoint" in args:
        from chat import model_tokenizer
        from evaluate import load_model
        model = load_model(args["eval_checkpoint"])
        result = evaluate_output(model, model_tokenizer(model))
        print(json.dumps({k: v for k, v in result.items() if k != "examples"}))
        for example in result["examples"]:
            print(json.dumps(example)[:800])
        sys.exit()
    if "show" in args:
        for seed in range(int(args["show"])):
            row = make(seed)
            if row:
                print(row["code"], "\n->", row["output"], "\n")
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    # Eval programs come from seeds far from the training ones, and training drops any exact duplicate of one. The
    # first sft programs (with a trace) become SFT demonstrations; RL uses the rest
    n_sft = int(args.get("sft", 50_000))
    evals = build(int(args.get("eval", 1000)), start=10**9)
    rows = build(int(args.get("train", 200_000)) + n_sft, start=0, exclude={r["code"] for r in evals})
    demos = [d for d in map(demonstration, rows[:n_sft]) if d]
    for name, part in [("eval", evals), ("train", rows[n_sft:]), ("sft", demos)]:
        with open(OUT / f"output_{name}.jsonl", "w") as f:
            for row in part:
                f.write(json.dumps(row) + "\n")
        print(name, len(part), flush=True)
