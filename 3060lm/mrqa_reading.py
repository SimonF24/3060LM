"""
Reading demonstrations from MRQA's training sets (NewsQA, TriviaQA-web, SearchQA, HotpotQA, Natural Questions; SQuAD is
left out, all of it is already in SFT), in the model's search format: a search call with the question, three ~100-word
passages, and the answer copied as written in them.

Each context is stripped of its markup ([DOC], [TLE], [PAR], [SEP], HTML tags) and cut into 100-word passages that
don't cross a title (titles come from [TLE] where the set has them). An answering item shows the first passage that
contains an annotated answer among two other passages of the same context (or of another context of the set when it's
short), in random order, and its target is that answer. An abstaining item shows three passages that contain no answer
to its question, with the target "I don't know", so its label is exact rather than a string match against retrieval.
Questions are decontaminated against the TriviaQA and NQ validation questions the evals use (normalized exact match or
a shared 8-word sequence).

Writes data/qa/<out>.jsonl ({"messages": [...]}) for prepare_sft.py --messages=<out>.

Usage: python mrqa_reading.py --out=reading-mrqa [--answering=12000 --abstaining=11000]   # per set
"""
import glob
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq

from qa import ABSTAIN, find_answer, load_questions, normalize, search_query

ROOT = Path(__file__).parent.parent
SETS = ["NewsQA", "TriviaQA-web", "SearchQA", "HotpotQA", "NaturalQuestionsShort"]
WORDS = 100
NGRAM = 8


def passages(context: str) -> list[tuple[str, str]]:
    """(title, text) passages of about WORDS words, never crossing a title."""
    context = re.sub(r"<[^>]{1,40}>", " ", context)  # NQ's HTML table and list tags
    out, title, words, reading_title = [], "", [], False
    for word in context.split():
        if word in ("[DOC]", "[PAR]", "[SEP]"):
            reading_title = False
            continue
        if word == "[TLE]":
            if words:
                out.append((title, " ".join(words)))
            title, words, reading_title = "", [], True
            continue
        if reading_title:
            title = f"{title} {word}".strip()
            continue
        words.append(word)
        if len(words) == WORDS:
            out.append((title, " ".join(words)))
            words = []
    if words:
        out.append((title, " ".join(words)))
    return out


def results(chosen: list[tuple[str, str]]) -> str:
    return "".join(f"[{k}] {title}: {text}\n" if title else f"[{k}] {text}\n" for k, (title, text) in enumerate(chosen, 1))


def ngrams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def main():
    args = dict(a.removeprefix("--").split("=", 1) for a in sys.argv[1:] if "=" in a)
    out, n_answer, n_abstain = args["out"], int(args.get("answering", 12000)), int(args.get("abstaining", 11000))
    eval_questions = [q for name in ["triviaqa", "nq"] for q, _ in load_questions(name, "validation")]
    eval_exact = {normalize(q) for q in eval_questions}
    eval_grams = set().union(*(ngrams(q) for q in eval_questions))
    rows = {s: [] for s in SETS}
    for f in sorted(glob.glob(str(ROOT / "data/raw/mrqa/plain_text/train-*.parquet"))):
        for r in pq.read_table(f, columns=["subset", "context", "question", "detected_answers", "answers"]).to_pylist():
            if r["subset"] in rows:
                rows[r["subset"]].append(r)
    rng = random.Random(0)
    demos, stats = [], {}
    for name in SETS:
        pool = rows[name]
        rng.shuffle(pool)
        answering, abstaining, dropped = [], [], 0
        for r in pool:
            if len(answering) >= n_answer and len(abstaining) >= n_abstain:
                break
            q = " ".join(r["question"].split())
            if normalize(q) in eval_exact or not ngrams(q).isdisjoint(eval_grams):
                dropped += 1
                continue
            answers = list(dict.fromkeys(r["detected_answers"]["text"] + r["answers"]))
            ps = passages(r["context"])
            hits = [p for p in ps if find_answer(p[1], answers)]
            misses = [p for p in ps if not find_answer(p[1], answers)]
            other = passages(rng.choice(pool)["context"])  # filler when the context is short
            other = [p for p in other if not find_answer(p[1], answers)]
            query = search_query(q)
            if hits and len(answering) < n_answer and len(misses) + len(other) >= 2:
                fill = rng.sample(misses, min(2, len(misses)))
                fill += rng.sample(other, 2 - len(fill))
                chosen = [hits[0]] + fill
                rng.shuffle(chosen)
                text = results(chosen)
                answer = find_answer(text, answers)
                answering.append(f'>>> search("{query}")\n{text}#### {answer}')
                demos.append((q, answering[-1]))
            elif len(abstaining) < n_abstain and len(misses) + len(other) >= 3:
                chosen = rng.sample(misses, min(3, len(misses)))
                chosen += rng.sample(other, 3 - len(chosen))
                rng.shuffle(chosen)
                abstaining.append(f'>>> search("{query}")\n{results(chosen)}#### {ABSTAIN}')
                demos.append((q, abstaining[-1]))
        stats[name] = {"answering": len(answering), "abstaining": len(abstaining), "decontaminated": dropped}
    rng.shuffle(demos)
    with open(ROOT / "data/qa" / f"{out}.jsonl", "w") as f:
        for q, reply in demos:
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]}) + "\n")
    print(json.dumps(stats), f"{len(demos):,} demonstrations", flush=True)


if __name__ == "__main__":
    main()
