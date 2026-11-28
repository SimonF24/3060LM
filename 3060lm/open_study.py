"""
A CPU check for a results-list search tool: instead of three whole passages, search returns the top N as a title and a
short query-biased snippet each, and the model opens the ones to read. Before any training: how often is the answer
in what it could open, how often do the snippets themselves show it, and do snippets carry ranking information beyond
BM25's order (a simple reranker on snippet and title overlap with the question, as a stand-in for a learned one)?

For the first `limit` TriviaQA and NQ validation questions: BM25 top N for the question; a passage's snippet is the
SNIPPET-word window with the most distinct query words. Reports, as fractions of questions:
  bm25@k            an answer in BM25's top k passages (k = 1, 2, 3, N)
  snippet_any       an answer inside some snippet of the list (answerable from the list alone)
  rerank@k          an answer in the top k after reranking by snippet + title overlap
  list_tokens       the mean length of the list in the model's tokens

Usage: python open_study.py [--limit=1000 --n=10]   # appends to results/open_study.jsonl
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parent.parent
SNIPPET = 20
N = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--n=")), 10))
_state = {}


def terms(text: str, stop: set) -> set:
    return {w.lower() for w in re.findall(r"\w+", text) if w.lower() not in stop}


def snippet(text: str, query_terms: set) -> str:
    words = text.split()
    if len(words) <= SNIPPET:
        return " ".join(words)
    best, best_score = 0, -1
    for i in range(0, len(words) - SNIPPET + 1, 2):
        score = len({w.lower().strip(",.;:!?()'\"") for w in words[i:i + SNIPPET]} & query_terms)
        if score > best_score:
            best, best_score = i, score
    return " ".join(words[best:best + SNIPPET])


def study(item: tuple[str, list[str]]) -> dict:
    from qa import find_answer, search_query
    from search import STOPWORDS, Searcher
    from tokenizers import Tokenizer
    if not _state:
        _state["searcher"] = Searcher()
        _state["tok"] = Tokenizer.from_file(str(ROOT / "tokenizer/stem32k-v2.json"))
    question, answers = item
    q_terms = terms(question, STOPWORDS)
    results = _state["searcher"](search_query(question), N)
    has = [find_answer(f"{t}: {x}", answers) is not None for t, x, _ in results]
    snippets = [snippet(x, q_terms) for _, x, _ in results]
    listing = "".join(f"[{k}] {t}: {s}\n" for k, ((t, _, _), s) in enumerate(zip(results, snippets), 1))
    # Reranker: distinct question words in the snippet, title words count double, BM25 rank breaks ties
    score = [len(terms(s, STOPWORDS) & q_terms) + 2 * len(terms(t, STOPWORDS) & q_terms) for (t, _, _), s in zip(results, snippets)]
    order = sorted(range(len(results)), key=lambda i: (-score[i], i))
    out = {f"bm25@{k}": any(has[:k]) for k in [1, 2, 3, N]}
    out |= {f"rerank@{k}": any(has[i] for i in order[:k]) for k in [1, 2, 3]}
    out["snippet_any"] = any(find_answer(s, answers) is not None for s in snippets)
    out["list_tokens"] = len(_state["tok"].encode(listing).ids)
    return out


def main():
    from qa import load_questions
    limit = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--limit=")), 1000))
    summary = {}
    for name in ["triviaqa", "nq"]:
        items = load_questions(name, "validation", 0, limit)
        with ProcessPoolExecutor(3) as pool:  # 3 workers: the CPU is shared with other jobs
            rows = list(pool.map(study, items, chunksize=20))
        counts = Counter(k for r in rows for k, v in r.items() if v is True)
        summary[name] = {k: round(counts[k] / len(rows), 4) for k in rows[0] if k != "list_tokens"}
        summary[name] |= {"list_tokens": round(sum(r["list_tokens"] for r in rows) / len(rows)), "n": len(rows)}
        print(name, json.dumps(summary[name]), flush=True)
    with open(ROOT / "results/open_study.jsonl", "a") as f:
        f.write(json.dumps({"limit": limit, "n_results": N, "snippet_words": SNIPPET, **summary}) + "\n")


if __name__ == "__main__":
    main()
