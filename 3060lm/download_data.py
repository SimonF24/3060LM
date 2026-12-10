"""
Downloads the pretraining shards from the Hugging Face Hub into data/raw/.

By default this fetches only the shards the speedruns use (about 3 GB).
Pass --all for the full set (about 10 GB), which is meant for the long final run.
Pass --candidates for the shards of the data comparison speedruns (about 1.9 GB): ClimbMix, Cosmopedia v2 and
python-edu. Pass --model3 for the third model's ClimbMix and python-edu shards (about 1.6 GB more).
Pass --posttrain for the post-training and evaluation data: smol-smoltalk, GSM8K, SVAMP, TinyGSM shards 0-16, SQuAD,
TriviaQA, NQ open, HumanEval, MBPP, and the DPR Wikipedia passages for the search tool (about 8.5 GB in all; index them afterwards
with python search.py --build).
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
# (repo, file, directory under data/raw), at the paths the post-training scripts read
POSTTRAIN_FILES = [
    *[("HuggingFaceTB/smol-smoltalk", f"data/train-{i:05d}-of-00004.parquet", "smol-smoltalk") for i in range(4)],
    ("HuggingFaceTB/smol-smoltalk", "data/test-00000-of-00001.parquet", "smol-smoltalk"),
    *[("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", "gsm8k") for split in ["train", "test"]],
    *[("ChilleD/SVAMP", f"data/{split}-00000-of-00001.parquet", "svamp") for split in ["train", "test"]],
    *[("TinyGSM/TinyGSM", f"data/train-{i:05d}-of-00017.parquet", "tinygsm") for i in range(12)],
    # Shard 12, never in SFT: the RL problem pool (rl.py --tasks=math,tinygsm), kept apart from the SFT shards
    ("TinyGSM/TinyGSM", "data/train-00012-of-00017.parquet", "tinygsm-rl"),
    # Shards 13-14, in no SFT or RL set: the fourth base's pretraining TinyGSM (prepare_sft.py --tinygsm_dir=tinygsm-more)
    *[("TinyGSM/TinyGSM", f"data/train-{i:05d}-of-00017.parquet", "tinygsm-more") for i in (13, 14)],
    # Shards 15-16, in nothing before sft-t15: with 0-11 and 13, the 15-shard combined SFT (data/raw/tinygsm-sft15 links them)
    *[("TinyGSM/TinyGSM", f"data/train-{i:05d}-of-00017.parquet", "tinygsm-extra") for i in (15, 16)],
    *[("rajpurkar/squad", f"plain_text/{split}-00000-of-00001.parquet", "squad") for split in ["train", "validation"]],
    *[("mandarjoshi/trivia_qa", f"unfiltered.nocontext/{split}-00000-of-00001.parquet", "triviaqa")
      for split in ["train", "validation"]],
    *[("google-research-datasets/nq_open", f"nq_open/{split}-00000-of-00001.parquet", "nq_open")
      for split in ["train", "validation"]],
    ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", "humaneval"),
    *[("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet", "mbpp") for split in ["train", "test"]],
]
# The 21M 100-word Wikipedia passages (December 2018) from the DPR release, which search.py indexes
WIKI_DPR_URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"
SPEEDRUN_SHARDS = [fineweb(0), finemath(0), finemath(1)]
EXTRA_SHARDS = [fineweb(1), fineweb(2), fineweb(3), *[finemath(i) for i in range(2, 7)]]

def download_posttrain():
    import urllib.request
    for repo, filename, directory in POSTTRAIN_FILES:
        path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=RAW / directory)
        print("done", path, flush=True)
    path = RAW / "wiki_dpr/psgs_w100.tsv.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WIKI_DPR_URL, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
    print("done", path, flush=True)


if __name__ == "__main__":
    if "--posttrain" in sys.argv:
        download_posttrain()
        sys.exit()
    shards = SPEEDRUN_SHARDS + (EXTRA_SHARDS if "--all" in sys.argv else [])
    if "--candidates" in sys.argv:
        shards = CANDIDATE_SHARDS
    if "--model3" in sys.argv:
        shards = MODEL3_SHARDS
    for repo, filename in shards:
        path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=RAW / repo.split("/")[1])
        print("done", path, flush=True)
