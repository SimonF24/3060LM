"""
Held-out check of the planted-bug game's detective skill (detect_game.py), greedy, one reply per board:

  planted  boards from the start checkpoint's right replies to GSM8K test questions (never trained on), built once
           with a fixed seed and saved (training_runs/detect_eval_boards.jsonl): buggy boards fixed exactly (only the
           planted line changed, right output), buggy boards with a right output, clean boards kept as they are,
           clean boards still right
  real     the model's own wrong programs (training_runs/fix_pool_r2.jsonl, rl-vote-read-r1-v3's replies to GSM8K
           training problems 0-2699, the first 300): repaired to the right answer, and how many lines changed

Usage: python detect_eval.py ../training_runs/<name>/final.pt [more checkpoints ...]
"""
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).parent.parent
BOARDS = ROOT / "training_runs/detect_eval_boards.jsonl"
START = ROOT / "training_runs/sft-vote-read-r1-v3/final.pt"


def build():
    import torch
    from chat import generate, gsm8k_problems, model_tokenizer, prompt_ids
    from detect_game import make_board
    from evaluate import load_model
    from mc_credit_study import program_right
    model = load_model(str(START))
    tok = model_tokenizer(model)
    pool = gsm8k_problems()
    torch.manual_seed(8)
    replies = generate(model, [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _ in pool], 320,
                       temperature=1.0, top_k=0, tokenizer=tok, details=True)
    rng = random.Random(8)
    with open(BOARDS, "w") as f:
        for (q, a), r in zip(pool, replies):
            text = tok.decode(r["tokens"])
            if r["ended"] and program_right(text, a):
                board = make_board(q, a, text, rng)
                if board:
                    f.write(json.dumps({"prompt": board[0], **board[1]}) + "\n")


def main():
    from chat import generate, model_tokenizer, prompt_ids, python_tool
    from detect_game import PROMPT, changed_lines, reward
    from evaluate import load_model
    if not BOARDS.exists():
        build()
    boards = [json.loads(line) for line in open(BOARDS)]
    real = [json.loads(line) for line in open(ROOT / "training_runs/fix_pool_r2.jsonl")][:300]
    for checkpoint in sys.argv[1:]:
        model = load_model(checkpoint)
        tok = model_tokenizer(model)
        prompts = [b["prompt"] for b in boards] + [PROMPT.format(question=r["question"], code=r["code"]) for r in real]
        replies = generate(model, [prompt_ids(tok, [{"role": "user", "content": p}]) for p in prompts], 320,
                           tokenizer=tok, details=True)
        texts = [tok.decode(r["tokens"]) for r in replies]
        scores = [reward(t, b, python_tool) for t, b in zip(texts, boards)]
        buggy = [s for s, b in zip(scores, boards) if b["line"] is not None]
        clean = [s for s, b in zip(scores, boards) if b["line"] is None]
        repaired, lines = [], []
        for t, r in zip(texts[len(boards):], real):
            board = {"code": r["code"], "function": r["function"], "line": -1, "gold": r["answer"]}
            ok = reward(t, board, python_tool) > 0
            repaired.append(ok)
            if ok:
                import re
                lines.append(len(changed_lines(r["code"], re.search(r"```python\n(.*?)```", t, re.S).group(1))))
        result = {"checkpoint": checkpoint, "boards": len(boards), "buggy": len(buggy), "clean": len(clean),
                  "buggy_exact_fix": round(float(np.mean([s == 1 for s in buggy])), 4),
                  "buggy_right_output": round(float(np.mean([s > 0 for s in buggy])), 4),
                  "clean_kept": round(float(np.mean([s == 1 for s in clean])), 4),
                  "clean_right_output": round(float(np.mean([s > 0 for s in clean])), 4),
                  "real": len(real), "real_repaired": round(float(np.mean(repaired)), 4),
                  "real_lines_changed": round(float(np.mean(lines)), 2) if lines else None}
        print(json.dumps(result), flush=True)
        with open(ROOT / "results/detect_eval.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
