"""
The planted-bug game's detective (RESEARCH.md RL item 8, phase 0): a board is a math word problem and a Python program
meant to solve it, either correct (one of the model's own right replies) or with one planted bug (planted_bug_study.plant:
a number, operator or variable edit in one line that changes the program's output). The detective replies with the program,
fixed or kept (the model's own format: a first probe asking for 'Line N: fix' was answered in that form 1 time in 320,
while the model rewrote the program, sometimes fixing exactly the planted line). Rewards, by running the reply's program:

  right output and the right edit (only the planted line; none on a clean board)   1
  right output, other edits (the problem solved again rather than the bug fixed)     0.5
  wrong output or no program                                                         0

Used by rl.py (--tasks=math,detect): boards come from earlier steps' right math replies.
"""
import difflib
import random
import re

from mc_credit_study import PROGRAM
from planted_bug_study import plant

PROMPT = ("Here is a math word problem and a Python program meant to solve it. Check the program. If a line is wrong, "
          "fix it, changing as little as you can; if it's right, keep it as it is. Reply with the whole program."
          "\n\nProblem: {question}\n\n```python\n{code}```")


def make_board(question: str, gold: float, reply_text: str, rng: random.Random, clean_share: float = 1 / 3):
    """(prompt text, board dict) from a right reply: buggy, or clean with probability clean_share; None if there's no
    program or no valid bug."""
    match = PROGRAM.search(reply_text)
    if not match:
        return None
    code, function = match.group(1), match.group(2)
    line = None
    if rng.random() >= clean_share:
        planted = plant(reply_text, rng.choice(["number", "operator", "variable"]), rng)
        if planted is None:
            return None
        new_code = PROGRAM.search(planted[0]).group(1)
        changed = [n for n, (a, b) in enumerate(zip(code.split("\n"), new_code.split("\n"))) if a != b]
        if len(changed) != 1:
            return None
        code, line = new_code, changed[0]
    return PROMPT.format(question=question, code=code), {"code": code, "function": function, "line": line, "gold": gold}


def changed_lines(before: str, after: str) -> set[int]:
    """Indices of `before`'s lines that a minimal line diff replaces or deletes (trailing spaces ignored)."""
    out = set()
    a = [l.rstrip() for l in before.rstrip("\n").split("\n")]
    b = [l.rstrip() for l in after.rstrip("\n").split("\n")]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op != "equal":
            out |= set(range(i1, max(i2, i1 + 1)))
    return out


def reward(reply_text: str, board: dict, run) -> float:
    """The reply's first program, run with pytool (run(code, function) -> output text). 1 for a right output with the
    right edit (only the planted line on a buggy board, none on a clean one), 0.5 for a right output otherwise, 0 for a
    wrong output or no program."""
    match = re.search(r"```python\n(.*?)```", reply_text, re.S)
    if not match:
        return 0.0
    code = match.group(1)
    function = re.search(r"def (\w+)\(", code)
    try:
        right = function is not None and abs(float(run(code, function.group(1)).strip().replace(",", "")) - board["gold"]) < 1e-4
    except ValueError:
        right = False
    if not right:
        return 0.0
    edits = changed_lines(board["code"], code)
    exact = edits == set() if board["line"] is None else edits == {board["line"]}
    return 1.0 if exact else 0.5
