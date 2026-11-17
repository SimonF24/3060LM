"""
The downstream check for a pretraining run: what a base is worth after post-training, which BPB and the multiple-choice
benchmarks don't show at speedrun scale. A short SFT at the base's own context on a fixed mix (TinyGSM solutions with
the Python tool, SQuAD reading, some chat; built by the prepare_sft.py command below), then GSM8K and SVAMP with the
Python tool and the SQuAD reading check on the items that fit. Every base gets the same data, steps and settings.

Results are appended to downstream.jsonl.

Usage: python prepare_sft.py --out=sft-downstream512 --seq_len=512 --reading=1 --tinygsm_shards=1 --tinygsm_groups=100 \
           --smoltalk_groups=5 --gsm8k_repeats=0      # once
       python downstream.py <pretraining run name> [more runs ...]
"""
import json
from pathlib import Path
import subprocess
import sys

import torch

from chat import evaluate_math, model_tokenizer
from evaluate import load_model
from qa import evaluate_reading

ROOT = Path(__file__).parent.parent
# The SFT data tokenized with each tokenizer (the -v2 set: the same command with --tokenizer=tokenizer/stem32k-v2.json)
DATA = {"tokenizer/stem32k.json": ROOT / "data/sft-downstream512",
        "tokenizer/stem32k-v2.json": ROOT / "data/sft-downstream512-v2"}


def check(run: str) -> dict:
    name = f"ds-{run}"
    tokenizer_path = torch.load(ROOT / f"training_runs/{run}/final.pt", map_location="cpu",
                                weights_only=False)["model_config"].get("tokenizer", "tokenizer/stem32k.json")
    done = [json.loads(line)["name"] for line in open(ROOT / "sft_results.jsonl")]
    if name not in done or not (ROOT / f"training_runs/{name}/final.pt").exists():  # else reuse the finished SFT
        subprocess.run([sys.executable, "sft.py", f"--name={name}", f"--init={ROOT}/training_runs/{run}/final.pt",
                        f"--data_dir={DATA[tokenizer_path]}", "--batch_size=16", "--grad_accum=8", "--benchmarks=",
                        "--eval_every=100000"], check=True, cwd=Path(__file__).parent)
    sft = [json.loads(line) for line in open(ROOT / "sft_results.jsonl")]
    sft = [r for r in sft if r["name"] == name][-1]
    model = load_model(str(ROOT / f"training_runs/{name}/final.pt"))
    tokenizer = model_tokenizer(model)
    result = {"run": run, "sft": name, "chat_val_loss": sft["val_loss"], "sft_min": sft["train_min"]}
    for benchmark in ["gsm8k", "svamp"]:
        scores = evaluate_math(model, tokenizer, benchmark)
        result[benchmark] = {k: v for k, v in scores.items() if k != "examples"}
    reading = evaluate_reading(model, tokenizer, "squad", limit=3000, fit=model.config.max_seq_len)
    result["reading"] = {k: v for k, v in reading.items() if k != "examples"}
    print(run, json.dumps(result), flush=True)
    with open(ROOT / "downstream.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    del model
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    for run in sys.argv[1:]:
        check(run)
