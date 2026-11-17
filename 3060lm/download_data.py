"""
Downloads the pretraining shards from the Hugging Face Hub into data/raw/.

By default this fetches only the shards the speedruns use (about 3 GB).
Pass --all for the full set (about 10 GB), which is meant for the long final run.
Pass --candidates for the shards of the data comparison speedruns (about 1.9 GB): ClimbMix, Cosmopedia v2 and
python-edu. Pass --model3 for the third model's ClimbMix and python-edu shards (about 1.6 GB more).
"""
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download

RAW = Path(__file__).parent.parent / "data/raw"


def fineweb(i: int) -> tuple[str, str]:
    return "HuggingFaceFW/fineweb-edu", f"sample/10BT/{i:03d}_00000.parquet"


def finemath(i: int) -> tuple[str, str]:
    return "HuggingFaceTB/finemath", f"finemath-4plus/train-{i:05d}-of-00064.parquet"


# Candidate sources for the data comparison: a web mix clustered and reweighted for benchmark scores, synthetic
# textbooks written by Mixtral, and educational Python files (SmolLM's python-edu, with the file contents included)
CANDIDATE_SHARDS = [
    *[("karpathy/climbmix-400b-shuffle", f"shard_{i:05d}.parquet") for i in range(3)],
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet"),
    *[("Avelina/python-edu-cleaned", f"data/train-{i:05d}-of-00027.parquet") for i in range(2)],
]
# The third model's 24-hour run (about 2.2B tokens: ClimbMix 30%, python-edu 15%, the rest from the full FineWeb-Edu
# and FineMath sets): about 820M ClimbMix and 450M python-edu tokens, 1.6 GB more than --candidates
MODEL3_SHARDS = [
    *[("karpathy/climbmix-400b-shuffle", f"shard_{i:05d}.parquet") for i in range(15)],
    *[("Avelina/python-edu-cleaned", f"data/train-{i:05d}-of-00027.parquet") for i in range(3)],
]
SPEEDRUN_SHARDS = [fineweb(0), finemath(0), finemath(1)]
EXTRA_SHARDS = [fineweb(1), fineweb(2), fineweb(3), *[finemath(i) for i in range(2, 7)]]

if __name__ == "__main__":
    shards = SPEEDRUN_SHARDS + (EXTRA_SHARDS if "--all" in sys.argv else [])
    if "--candidates" in sys.argv:
        shards = CANDIDATE_SHARDS
    if "--model3" in sys.argv:
        shards = MODEL3_SHARDS
    for repo, filename in shards:
        path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=RAW / repo.split("/")[1])
        print("done", path, flush=True)
