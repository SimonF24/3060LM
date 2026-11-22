"""
The downstream check for a pretraining run: what a base is worth after post-training, which BPB and the multiple-choice
benchmarks don't show at speedrun scale. A short SFT at the base's own context on a fixed mix (TinyGSM solutions with
the Python tool, SQuAD reading, some chat; built by the prepare_sft.py command below), then GSM8K and SVAMP with the
Python tool and the SQuAD reading check on the items that fit. Every base gets the same data, steps and settings.

Results are appended to results/downstream.jsonl.

Usage: python prepare_sft.py --out=sft-downstream512 --seq_len=512 --reading=1 --tinygsm_shards=1 --tinygsm_groups=100 \
           --smoltalk_groups=5 --gsm8k_repeats=0      # once
       python downstream.py <pretraining run name> [more runs ...]
       python downstream.py --seq_len=1024 <runs ...>   # SFT at 1024 context (the -1024 data sets, the same command
           # with --seq_len=1024 --out=sft-downstream1024[-v2]), for bases that train at 1024 at the end; same tokens
           # per step as at 512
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
DATA = {"tokenizer/stem32k.json": "sft-downstream{seq_len}", "tokenizer/stem32k-v2.json": "sft-downstream{seq_len}-v2"}


def check(run: str, seq_len: int = 512) -> dict:
    name = f"ds-{run}" if seq_len == 512 else f"ds{seq_len}-{run}"
    tokenizer_path = torch.load(ROOT / f"training_runs/{run}/final.pt", map_location="cpu",
                                weights_only=False)["model_config"].get("tokenizer", "tokenizer/stem32k.json")
    done = [json.loads(line)["name"] for line in open(ROOT / "results/sft.jsonl")]
    if name not in done or not (ROOT / f"training_runs/{name}/final.pt").exists():  # else reuse the finished SFT
        subprocess.run([sys.executable, "sft.py", f"--name={name}", f"--init={ROOT}/training_runs/{run}/final.pt",
                        f"--data_dir={ROOT / 'data' / DATA[tokenizer_path].format(seq_len=seq_len)}",
                        f"--batch_size={16 * 512 // seq_len}", "--grad_accum=8", "--benchmarks=",
                        "--eval_every=100000"], check=True, cwd=Path(__file__).parent)
    sft = [json.loads(line) for line in open(ROOT / "results/sft.jsonl")]
    sft = [r for r in sft if r["name"] == name][-1]
    model = load_model(str(ROOT / f"training_runs/{name}/final.pt"))
    tokenizer = model_tokenizer(model)
    result = {"run": run, "sft": name, "seq_len": seq_len, "chat_val_loss": sft["val_loss"], "sft_min": sft["train_min"]}
    for benchmark in ["gsm8k", "svamp"]:
        scores = evaluate_math(model, tokenizer, benchmark)
        result[benchmark] = {k: v for k, v in scores.items() if k != "examples"}
    reading = evaluate_reading(model, tokenizer, "squad", limit=3000, fit=model.config.max_seq_len)
    result["reading"] = {k: v for k, v in reading.items() if k != "examples"}
    print(run, json.dumps(result), flush=True)
    with open(ROOT / "results/downstream.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    del model
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    seq_len = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--seq_len=")), 512))
    for run in [a for a in sys.argv[1:] if not a.startswith("--")]:
        check(run, seq_len)
