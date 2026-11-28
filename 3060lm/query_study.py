"""
How much factual QA is lost to searches that don't find the answer, and how much better queries could recover.

For TriviaQA and NQ validation questions (the first `limit` of each, as the QA evals use), it measures whether an
accepted answer appears in the passages returned (qa.find_answer), for several ways of searching:
  question        the question as the query, top 3 (what the model does now)
  question@k      the question, top 5, 10 and 20 (the ceiling for showing more passages)
  entities        only the question's named spans (capitalized runs, quoted text, numbers) as phrases, plus its rarest words
  title           the named spans searched against passage titles only
  two searches    the question's top 3 plus the entities query's top 3 (what one follow-up search could add)
  oracle          any of the queries' top 3 (the ceiling for choosing among them)

Usage: python query_study.py [--limit=1000]   # writes results/query_study.jsonl
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parent.parent
_searcher = None


def named_spans(question: str) -> list[str]:
    """Capitalized runs not at the start (or at the start if two words long or more), quoted text, numbers."""
    spans = re.findall(r'"([^"]+)"', question)
    words = question.rstrip("?").split()
    run = []
    for i, w in enumerate(words + ["."]):
        clean = w.strip(",.;:!?()'\"")
        if clean[:1].isupper() and (i > 0 or (len(words) > 1 and words[1][:1].isupper())):
            run.append(clean)
        else:
            if run:
                spans.append(" ".join(run))
            run = []
    spans += re.findall(r"\b\d[\d,.]*\b", question)
    return list(dict.fromkeys(s for s in spans if s))


def run_query(text: str, fields: list[str], k: int) -> list:
    hits = _searcher.searcher.search(_searcher.index.parse_query(text, fields), k).hits
    return [(_searcher.searcher.doc(a)["title"][0], _searcher.searcher.doc(a)["text"][0], s) for s, a in hits]


def study(item: tuple[str, list[str]]) -> dict:
    global _searcher
    from qa import find_answer, search_query
    from search import STOPWORDS, Searcher, format_results
    if _searcher is None:
        _searcher = Searcher()
    question, answers = item
    found = lambda results: find_answer(format_results(results), answers) is not None
    base = _searcher(search_query(question), 20)
    out = {f"question@{k}": found(base[:k]) for k in [3, 5, 10, 20]}
    spans = named_spans(question)
    rare = [w for w in re.findall(r"\w+", question) if w.lower() not in STOPWORDS and not w[:1].isupper()]
    phrase = lambda s: '"' + " ".join(re.findall(r"\w+", s)) + '"'
    entity_query = " ".join([phrase(s) for s in spans] + rare[:3])
    entities = run_query(entity_query, ["title", "text"], 3) if entity_query.strip() else []
    title = run_query(" ".join(phrase(s) for s in spans), ["title"], 3) if spans else []
    out["entities"] = found(entities)
    out["title"] = found(title)
    out["two searches"] = found(base[:3] + entities)
    out["oracle"] = out["question@3"] or out["entities"] or out["title"]
    out["has spans"] = bool(spans)
    return out


def main():
    from qa import load_questions
    limit = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--limit=")), 1000))
    summary = {}
    for name in ["triviaqa", "nq"]:
        items = load_questions(name, "validation", 0, limit)
        with ProcessPoolExecutor(3) as pool:  # 3 workers: the CPU is shared with other jobs
            rows = list(pool.map(study, items, chunksize=20))
        counts = Counter(k for r in rows for k, v in r.items() if v)
        summary[name] = {k: round(counts[k] / len(rows), 4) for k in rows[0]} | {"n": len(rows)}
        print(name, json.dumps(summary[name]), flush=True)
    with open(ROOT / "results/query_study.jsonl", "a") as f:
        f.write(json.dumps({"limit": limit, **summary}) + "\n")


if __name__ == "__main__":
    main()
