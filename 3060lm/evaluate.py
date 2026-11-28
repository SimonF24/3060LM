"""
Scores a checkpoint on multiple-choice benchmarks, by likelihood: each option is appended to the
question, and the model's answer is the option it finds most likely: by total log-probability (accuracy), per byte
(acc_norm, the one comparable with published numbers) or relative to the option alone (acc_pmi). See score_benchmark.

Results are appended to results/benchmarks.jsonl. Small pretrained models score near chance on these, so
compare the standard errors before reading anything into a difference.

Usage: python evaluate.py [--bpb] ../training_runs/<name>/final.pt [more checkpoints ...]
       --bpb also records val BPB on every source in data/tokenized (the FineWeb-Edu / FineMath score, the candidate
       sources and the neutral Wikipedia set)
"""
import json
import math
from pathlib import Path
import re
import sys
import time

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from model import Transformer, TransformerConfig, cap_gpu_memory

ROOT = Path(__file__).parent.parent
BENCHMARK_DIR = ROOT / "data/benchmarks"
BOS_ID = 0  # <|endoftext|>, which also starts every training document
BATCH_SIZE = 64

# (Hugging Face repo, file, revision). ARC uses its test split because its validation split is
# small, and PIQA's test labels aren't public
FILES = {
    "hellaswag": ("rowan/hellaswag", "data/validation-00000-of-00001.parquet", "main"),
    "piqa": ("ybisk/piqa", "plain_text/validation/0000.parquet", "refs/convert/parquet"),
    "arc-easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", "main"),
    "arc-challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "main"),
}


def load_rows(name: str) -> list[dict]:
    repo, filename, revision = FILES[name]
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                           local_dir=BENCHMARK_DIR / name)
    return pq.read_table(path).to_pylist()


def clean_hellaswag(text: str) -> str:
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load_benchmark(name: str) -> list[tuple[str, list[str], int]]:
    """Returns (context, options, index of the correct option) for every question."""
    questions = []
    for row in load_rows(name):
        if name == "hellaswag":
            context = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
            questions.append((clean_hellaswag(context),
                              [" " + clean_hellaswag(e) for e in row["endings"]], int(row["label"])))
        elif name == "piqa":
            questions.append((f"Question: {row['goal']}\nAnswer:",
                              [" " + row["sol1"], " " + row["sol2"]], int(row["label"])))
        else:
            options = [" " + text for text in row["choices"]["text"]]
            answer = row["choices"]["label"].index(row["answerKey"])
            questions.append((f"Question: {row['question']}\nAnswer:", options, answer))
    return questions


@torch.no_grad()
def option_scores(model, sequences: list[tuple[list[int], list[int]]]) -> list[float]:
    """Total log-probability of each option's tokens given its context, batched by length for speed."""
    max_len = model.config.max_seq_len
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]) + len(sequences[i][1]))
    scores = [0.0] * len(sequences)
    for b in range(0, len(order), BATCH_SIZE):
        chunk = order[b:b + BATCH_SIZE]
        rows, option_starts = [], []
        for i in chunk:
            context, option = sequences[i]
            option = option[:max_len - 1]
            # The left of a long context is dropped, keeping the text closest to the option
            context = context[-(max_len - len(option)):]
            rows.append(context + option)
            option_starts.append(len(context))
        width = max(map(len, rows))
        x = torch.zeros(len(rows), width, dtype=torch.long)
        for j, row in enumerate(rows):
            x[j, :len(row)] = torch.tensor(row)
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1])
        log_probs = F.log_softmax(logits.float(), dim=-1)
        for j, i in enumerate(chunk):
            # Position p of the logits predicts token p + 1, so the option starts at start - 1
            positions = torch.arange(option_starts[j] - 1, len(rows[j]) - 1).cuda()
            scores[i] = log_probs[j, positions, x[j, positions + 1]].sum().item()
    return scores


def score_benchmark(model, tokenizer, name: str, bos_id: int = BOS_ID) -> dict:
    """
    Three ways to pick the option, from the same forward passes:
    - accuracy: the highest total log-probability, which favors short options
    - acc_norm: the highest log-probability per byte of the option, lm-eval's usual length correction (it divides by
      characters, the same for English text), so it's the one to compare with published small models
    - acc_pmi: total log-probability minus the option's log-probability after just "Answer:", which removes how likely
      the option is on its own
    """
    questions = load_benchmark(name)
    sequences, spans = [], []
    for context, options, _ in questions:
        context_ids = [bos_id] + tokenizer.encode(context).ids
        spans.append((len(sequences), len(sequences) + len(options)))
        sequences.extend((context_ids, tokenizer.encode(o).ids) for o in options)
    scores = option_scores(model, sequences)
    neutral = [bos_id] + tokenizer.encode("Answer:").ids
    unique = sorted({o for _, opts, _ in questions for o in opts})
    unconditional = dict(zip(unique, option_scores(model, [(neutral, tokenizer.encode(o).ids) for o in unique])))
    n = len(questions)
    result = {}
    for metric in ["accuracy", "acc_norm", "acc_pmi"]:
        correct = 0
        for (start, end), (_, options, answer) in zip(spans, questions):
            if metric == "accuracy":
                value = [scores[start + k] for k in range(len(options))]
            elif metric == "acc_norm":
                value = [scores[start + k] / len(o.encode("utf-8")) for k, o in enumerate(options)]
            else:
                value = [scores[start + k] - unconditional[o] for k, o in enumerate(options)]
            correct += max(range(len(options)), key=value.__getitem__) == answer
        accuracy = correct / n
        result[metric] = round(accuracy, 4)
        result["std_err" if metric == "accuracy" else f"{metric}_std_err"] = round(math.sqrt(accuracy * (1 - accuracy) / n), 4)
    result["chance"] = round(sum(1 / len(options) for _, options, _ in questions) / n, 4)
    result["n"] = n
    return result


def load_model(checkpoint_path: str):
    cap_gpu_memory()
    ckpt = torch.load(checkpoint_path, map_location="cuda")
    # head_dim is derived in TransformerConfig.__post_init__, so it isn't a constructor argument
    model_config = {k: v for k, v in ckpt["model_config"].items() if k != "head_dim"}
    model = Transformer(TransformerConfig(**model_config)).cuda()
    model.load_state_dict(ckpt["model"])
    return model.eval()


if __name__ == "__main__":
    from chat import model_tokenizer
    for checkpoint_path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        model = load_model(checkpoint_path)
        tokenizer = model_tokenizer(model)
        result = {"checkpoint": str(Path(checkpoint_path).resolve().relative_to(ROOT))}
        t0 = time.perf_counter()
        if "--bpb" in sys.argv:
            from train import Config, evaluate_bpb
            from train import TOKENIZED
            cfg = Config(data_dir=str(TOKENIZED[model.config.tokenizer]))
            sources = sorted(p.parent.name for p in Path(cfg.data_dir).glob("*/val.bin"))
            cfg.eval_also = [s for s in sources if s not in cfg.mix]
            result["val_bpb"] = {k: round(v, 4) for k, v in evaluate_bpb(model, cfg).items()}
            print("val_bpb", result["val_bpb"], flush=True)
        for name in FILES:
            result[name] = score_benchmark(model, tokenizer, name)
            print(name, result[name], flush=True)
        result["eval_s"] = round(time.perf_counter() - t0)
        print(result["checkpoint"], f"in {result['eval_s']} s", flush=True)
        with open(ROOT / "results/benchmarks.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
        del model
        torch.cuda.empty_cache()
