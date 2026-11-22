"""
The post-training table for a chat checkpoint, as in RESULTS.md's second-model section: GSM8K and SVAMP with the Python
tool, SQuAD reading with the paragraph handed (first 2,000) and with real BM25 results that contain an answer,
TriviaQA (first 2,000) and NQ (all 3,610) with search and the +1 / 0 / -1 score, HumanEval and MBPP (codeeval.py),
chat val loss on an SFT set's val split, and the log-probability benchmarks. Results are appended to results/posttrain.jsonl.

Chat val loss is per token, so it compares only between models with the same tokenizer.

Usage: python posteval.py --val_data=sft-v3 ../training_runs/<name>/final.pt [more checkpoints ...]
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from chat import evaluate_math, model_tokenizer
from codeeval import evaluate_code
from evaluate import FILES, load_model, score_benchmark
from qa import evaluate_qa, evaluate_reading
from sft import val_loss

ROOT = Path(__file__).parent.parent


def drop_examples(scores: dict) -> dict:
    return {k: v for k, v in scores.items() if k != "examples"}


def post_eval(checkpoint: str, val_data: str) -> dict:
    model = load_model(checkpoint)
    tokenizer = model_tokenizer(model)
    result = {"checkpoint": str(Path(checkpoint).resolve().relative_to(ROOT)), "val_data": val_data}
    t0 = time.perf_counter()
    data = ROOT / "data" / val_data
    result["chat_val_loss"] = round(val_loss(model, np.load(data / "val_ids.npy"), np.load(data / "val_mask.npy"), 8), 4)
    model.eval()  # val_loss leaves the model in train mode
    for benchmark in ["gsm8k", "svamp"]:
        result[benchmark] = drop_examples(evaluate_math(model, tokenizer, benchmark))
    result["reading_squad"] = drop_examples(evaluate_reading(model, tokenizer, "squad"))
    # The first 1,000 questions of each dataset, which gives the 874 items of the earlier tables
    result["reading_retrieved"] = drop_examples(evaluate_reading(model, tokenizer, "retrieved", limit=1000))
    result["triviaqa"] = drop_examples(evaluate_qa(model, tokenizer, "triviaqa", limit=2000))
    result["nq"] = drop_examples(evaluate_qa(model, tokenizer, "nq", limit=0))
    for benchmark in ["humaneval", "mbpp"]:  # code, pass@1 from greedy replies (codeeval.py)
        result[benchmark] = drop_examples(evaluate_code(model, tokenizer, benchmark))
    for name in FILES:
        result[name] = score_benchmark(model, tokenizer, name)
    result["eval_s"] = round(time.perf_counter() - t0)
    print(json.dumps(result), flush=True)
    with open(ROOT / "results/posttrain.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    del model
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    val_data = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--val_data="))
    for checkpoint in [a for a in sys.argv[1:] if not a.startswith("--")]:
        post_eval(checkpoint, val_data)
