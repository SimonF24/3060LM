"""
Builds the pretraining data for the general STEM-leaning mix.

1. Trains a 32k byte-level BPE tokenizer on a sample of each source
   (GPT-4 style pre-tokenization, but digits are split one per token, which helps arithmetic)
   (skipped with --tokenizer=<path>, which uses an existing tokenizer, such as a distillation teacher's)
2. Tokenizes every source into data/tokenized/<source>/{train,val}.bin (uint16)
   (--neutral instead writes only data/tokenized/wiki-neutral/val.bin: Wikipedia passages, for comparing mixes)
   (--from_sft=<dir> --name=<source> instead turns a prepare_sft.py set into a pretraining source: its conversations
   in the chat format, padding removed, for mid-training; val is the set's own val split)
   The first VAL_DOCS documents of each source are held out as a fixed val set, and the
   number of UTF-8 bytes in the val text is saved so we can report bits-per-byte (BPB),
   which stays comparable even if we change the tokenizer later.
"""
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data/raw"
# Pass --out=<path under the repo root> to keep a larger tokenized set apart from the speedrun data
OUT = ROOT / next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), "data/tokenized")
# Pass --vocab=<size> to train a differently sized tokenizer
VOCAB_SIZE = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--vocab=")), 32_768))
TOKENIZER_PATH = ROOT / f"tokenizer/stem{VOCAB_SIZE // 1024}k.json"
# Pass --tokenizer=<path under the repo root> to tokenize with an existing tokenizer, such as a distillation teacher's
TOKENIZER_PATH = ROOT / next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tokenizer=")), TOKENIZER_PATH)
# Pass --train_tokenizer=<name> --tokenizer_sources=a,b,... to train tokenizer/<name>.json on those sources' samples
# (from SOURCES or CANDIDATES) and stop; tokenize with it afterwards through --tokenizer
TRAIN_TOKENIZER = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--train_tokenizer=")), None)
TOKENIZER_SOURCES = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--tokenizer_sources=")),
                         None)

SOURCES = {
    "fineweb-edu": sorted((RAW / "fineweb-edu/sample/10BT").glob("*.parquet")),
    "finemath": sorted((RAW / "finemath/finemath-4plus").glob("*.parquet")),
}
CANDIDATES = {  # data comparison sources (download_data.py --candidates), tokenized with the existing tokenizer
    "climbmix": sorted((RAW / "climbmix-400b-shuffle").glob("*.parquet")),
    "cosmopedia": sorted((RAW / "smollm-corpus/cosmopedia-v2").glob("*.parquet")),
    "python-edu": sorted((RAW / "python-edu-cleaned/data").glob("*.parquet")),
}
# Pass --sources=a,b to tokenize only those sources (from SOURCES or CANDIDATES), keeping what's already in OUT
SELECTED = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--sources=")), None)
# Pass --max_files=name:n,... to tokenize only a source's first n files, so a run's data takes only the disk it needs
MAX_FILES = dict((kv.split(":")[0], int(kv.split(":")[1])) for a in sys.argv[1:] if a.startswith("--max_files=")
                 for kv in a.split("=", 1)[1].split(","))
for _name, _limit in MAX_FILES.items():
    for _table in (SOURCES, CANDIDATES):
        if _name in _table:
            _table[_name] = _table[_name][:_limit]
if "--speedrun-shards" in sys.argv:  # only the shards speedruns use, even if more have been downloaded
    SOURCES = {"fineweb-edu": SOURCES["fineweb-edu"][:1], "finemath": SOURCES["finemath"][:2]}
TOKENIZER_SAMPLE_BYTES = 400_000_000  # per source, keeps tokenizer training RAM modest
VAL_DOCS = 5_000

END_OF_TEXT = "<|endoftext|>"
SPECIAL_TOKENS = [END_OF_TEXT, "<pad>", "<|im_start|>", "<|im_end|>",
                  "<|system|>", "<|user|>", "<|assistant|>"]
# GPT-4 (cl100k) split pattern, with \p{N}{1,3} changed to \p{N} so every digit is its own token
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def iter_docs(files):
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(columns=["text"], batch_size=1024):
            yield from batch.column(0).to_pylist()


def train_tokenizer(sources: dict | None = None, path: Path | None = None):
    sources = sources or SOURCES
    path = path or TOKENIZER_PATH

    def sample():
        for files in sources.values():
            n = 0
            for doc in iter_docs(files):
                yield doc
                n += len(doc)
                if n > TOKENIZER_SAMPLE_BYTES:
                    break

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=True)
    tok.train_from_iterator(sample(), trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))


_tok = None
def _encode(docs):
    global _tok
    if _tok is None:
        _tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    eot = _tok.token_to_id(END_OF_TEXT)
    out = []
    for ids in _tok.encode_batch_fast(docs):
        # Each document is prefixed with <|endoftext|> so it acts as a BOS token
        out.append(np.array([eot] + ids.ids, dtype=np.uint16))
    return np.concatenate(out), sum(len(d.encode("utf-8")) for d in docs)


def chunks(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def tokenize_source(name, files):
    (OUT / name).mkdir(parents=True, exist_ok=True)
    docs = iter_docs(files)
    val_docs = [next(docs) for _ in range(VAL_DOCS)]
    val_ids, val_bytes = _encode(val_docs)
    val_ids.tofile(OUT / name / "val.bin")
    meta = {"val_tokens": len(val_ids), "val_bytes": val_bytes}

    n_train = 0
    with open(OUT / name / "train.bin", "wb") as f, Pool(10) as pool:
        for ids, _ in tqdm(pool.imap(_encode, chunks(docs, 2048)), desc=name, unit=" chunks"):
            ids.tofile(f)
            n_train += len(ids)
    meta["train_tokens"] = n_train
    (OUT / name / "meta.json").write_text(json.dumps(meta, indent=2))
    print(name, meta)


def neutral_val(stride: int = 1000):
    """
    A val-only source from none of the training mixes: every stride-th of the DPR Wikipedia passages (Dec 2018, 21M
    100-word passages, the search tool's corpus), as "title\ntext" documents. Web crawls contain some Wikipedia, so
    it's neutral between mixes rather than unseen.
    """
    import csv
    import gzip
    csv.field_size_limit(1 << 24)
    docs = []
    with gzip.open(RAW / "wiki_dpr/psgs_w100.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for n, (_, text, title) in enumerate(reader):
            if n % stride == 0:
                docs.append(f"{title}\n{text}")
    ids, n_bytes = _encode(docs)
    (OUT / "wiki-neutral").mkdir(parents=True, exist_ok=True)
    ids.tofile(OUT / "wiki-neutral" / "val.bin")
    meta = {"val_tokens": len(ids), "val_bytes": n_bytes, "train_tokens": 0, "docs": len(docs), "stride": stride}
    (OUT / "wiki-neutral" / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wiki-neutral", meta)


def sft_source(sft_dir: str, name: str):
    """
    Pretraining source from a prepare_sft.py set: its packed rows with the padding removed, so conversations (each
    starting with <|endoftext|>) follow one another like documents and are trained on whole, prompts included.
    """
    PAD = 1  # chat.py's <pad>
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    meta = {"from_sft": sft_dir}
    for split in ["train", "val"]:
        rows = np.load(ROOT / "data" / sft_dir / f"{split}_ids.npy")
        ids = rows[rows != PAD]
        ids.tofile(OUT / name / f"{split}.bin")
        meta[f"{split}_tokens"] = len(ids)
        if split == "val":  # UTF-8 bytes of the text, special tokens excluded, for BPB
            meta["val_bytes"] = sum(len(tokenizer.decode(row[row != PAD].tolist()).encode("utf-8")) for row in rows)
    (OUT / name / "meta.json").write_text(json.dumps(meta, indent=2))
    print(name, meta)


if __name__ == "__main__":
    if "--from_sft" in " ".join(sys.argv):
        args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
        sft_source(args["from_sft"], args["name"])
        sys.exit()
    if TRAIN_TOKENIZER:
        everything = {**SOURCES, **CANDIDATES}
        train_tokenizer({n: everything[n] for n in TOKENIZER_SOURCES}, ROOT / f"tokenizer/{TRAIN_TOKENIZER}.json")
        sys.exit()
    if "--neutral" in sys.argv:  # only the neutral val set
        neutral_val()
        sys.exit()
    if not TOKENIZER_PATH.exists():
        train_tokenizer()
    for name, files in ({n: {**SOURCES, **CANDIDATES}[n] for n in SELECTED} if SELECTED else SOURCES).items():
        tokenize_source(name, files)
