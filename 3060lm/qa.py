"""
Open-domain question answering with the search tool and abstention: TriviaQA (unfiltered, no context) and Natural
Questions (open), answered against the DPR Wikipedia passages (search.py).

A reply ends with '#### <answer>' or '#### I don't know'. Grading uses the usual normalization (lowercase, no
punctuation, no articles, single spaces) and exact match against any accepted answer. The score is the RL reward
averaged over questions: +1 correct, 0 for abstaining and -1 wrong by default, so answering pays only when the
model is more likely right than wrong. The training splits are for SFT and RL; the validation splits are held out.

Reading comprehension (SQuAD v1.1) uses the same format, with the question's own paragraph as one of the search
results, so the model learns to find an answer in passages it's handed. evaluate_reading is the go/no-go check for
search: accuracy when the right passage is in the results.

Usage: python qa.py --recall [--limit=2000]   # how often BM25's top passages contain an answer
       python qa.py --demos                    # search demonstrations for the training questions, cached in data/qa
       python qa.py --reading                  # SQuAD reading demonstrations (train) and eval prefixes (validation)
       python qa.py --reading_order            # question-order test data (see build_reading_order)
       python qa.py --restate                  # restated-question test data (see build_restate)
       python qa.py --relabel=<checkpoint> [--per_dataset=25000 --samples=0 --temperature=0.6]
           # abstention targets from the model's own sampled answers, in data/qa/relabel_<name>.jsonl
"""
import random
import json
from multiprocessing import Pool
from pathlib import Path
import re
import string
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).parent.parent
FILES = {
    ("triviaqa", "train"): ROOT / "data/raw/triviaqa/unfiltered.nocontext/train-00000-of-00001.parquet",
    ("triviaqa", "validation"): ROOT / "data/raw/triviaqa/unfiltered.nocontext/validation-00000-of-00001.parquet",
    ("nq", "train"): ROOT / "data/raw/nq_open/nq_open/train-00000-of-00001.parquet",
    ("nq", "validation"): ROOT / "data/raw/nq_open/nq_open/validation-00000-of-00001.parquet",
    ("squad", "train"): ROOT / "data/raw/squad/plain_text/train-00000-of-00001.parquet",
    ("squad", "validation"): ROOT / "data/raw/squad/plain_text/validation-00000-of-00001.parquet",
}
DEMOS = ROOT / "data/qa"
ABSTAIN = "I don't know"
REWARDS = {"correct": 1.0, "abstain": 0.0, "wrong": -1.0}
# A second score with a small penalty for abstaining, which makes answering pay above 37.5% confidence instead of 50%;
# reported beside the main score, not used in training (RESEARCH.md, post-training item 4)
REWARDS_025 = {"correct": 1.0, "abstain": -0.25, "wrong": -1.0}


def normalize(text: str) -> str:
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def load_questions(name: str, split: str, start: int = 0, stop: int | None = None) -> list[tuple[str, list[str]]]:
    """(question, accepted answers) pairs."""
    table = pq.read_table(FILES[(name, split)], columns=["question", "answer"])
    rows = table.slice(start, (stop or table.num_rows) - start).to_pylist()
    if name == "triviaqa":
        return [(r["question"], list(dict.fromkeys([r["answer"]["value"]] + r["answer"]["aliases"]))) for r in rows]
    return [(r["question"][0].upper() + r["question"][1:] + "?", r["answer"]) for r in rows]


def final_answer(reply: str) -> str | None:
    """The text after the last '####', or None if there isn't one."""
    return reply.rsplit("####", 1)[1].strip() if "####" in reply else None


def grade(reply: str, answers: list[str]) -> str:
    """'correct', 'wrong' or 'abstain'. A reply without '####' counts as wrong (it never committed to an answer)."""
    answer = final_answer(reply)
    if answer is None:
        return "wrong"
    if normalize(answer) == normalize(ABSTAIN):
        return "abstain"
    return "correct" if normalize(answer) in {normalize(a) for a in answers} else "wrong"


def find_answer(passages: str, answers: list[str]) -> str | None:
    """An accepted answer as it's written in the passages (original casing), or None if none appears."""
    for answer in sorted(answers, key=len, reverse=True):
        if not normalize(answer):
            continue
        match = re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", passages, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def load_squad(split: str, start: int = 0, stop: int | None = None) -> list[dict]:
    """SQuAD rows: question, answers (unique, in order), title and context (the paragraph the answers come from)."""
    table = pq.read_table(FILES[("squad", split)], columns=["question", "answers", "title", "context"])
    rows = table.slice(start, (stop or table.num_rows) - start).to_pylist()
    return [{"question": r["question"].strip(), "answers": list(dict.fromkeys(r["answers"]["text"])),
             "title": r["title"].replace("_", " "), "context": r["context"]} for r in rows]


def search_query(question: str) -> str:
    return question.rstrip("?").replace('"', "").strip()


def search_demo(question: str, answers: list[str], search_tool) -> str:
    """
    A training reply that searches with the question, then answers with an accepted answer if one appears in the
    results (copied as written there) and abstains otherwise.
    """
    query = search_query(question)
    results = search_tool(query)
    answer = find_answer(results, answers)
    return f'>>> search("{query}")\n{results}#### {answer if answer else ABSTAIN}'


def reading_prefix(row: dict, searcher, results: int = 3) -> str:
    """
    A search call whose results hold the row's own paragraph at a random position among BM25 passages from other
    articles, so exactly one result is meant to contain the answer.
    """
    from search import format_results
    query = search_query(row["question"])
    others = [r for r in searcher(query, results + 5) if r[0] != row["title"]][:results - 1]
    passages = others[:]
    passages.insert(random.Random(row["question"]).randrange(len(others) + 1), (row["title"], row["context"], 0.0))
    return f'>>> search("{query}")\n{format_results(passages)}'


def _reading(job: tuple[str, int, int]) -> list[dict]:
    import search
    if search._searcher is None:
        search._searcher = search.Searcher()
    split, start, stop = job
    out = []
    for row in load_squad(split, start, stop):
        prefix = reading_prefix(row, search._searcher)
        out.append({"question": row["question"], "answers": row["answers"], "prefix": prefix,
                    "reply": f"{prefix}#### {row['answers'][0]}"})
    return out


def build_reading(chunk: int = 2_000):
    """Writes data/qa/reading_squad_<split>.jsonl: a reading demonstration (train) or eval prefix (validation) per row."""
    DEMOS.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation"]:
        n = pq.ParquetFile(FILES[("squad", split)]).metadata.num_rows
        with Pool(6) as pool, open(DEMOS / f"reading_squad_{split}.jsonl", "w") as f:
            for rows in pool.imap(_reading, [(split, s, min(s + chunk, n)) for s in range(0, n, chunk)]):
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"squad {split}: {n:,} rows", flush=True)


ORDERS = ("first", "last", "both")  # where the question goes relative to the passages


def order_message(question: str, passages: str, order: str) -> str:
    """The user message for the question-order test: the question before the passages, after them, or both."""
    return {"first": f"{question}\n\n{passages}", "last": f"{passages}\n\n{question}",
            "both": f"{question}\n\n{passages}\n\n{question}"}[order]


def build_reading_order(fit: int = 512):
    """
    Writes data/qa/reading_order_<split>.jsonl from the SQuAD reading data: question, answers and the 3 passages, for
    the items whose longest form (question in both places, plus the answer or a 32-token reply) fits in fit tokens, so
    every order trains and is scored on the same items. A recurrent model has to keep what it read in its state; this
    shows how much knowing the question first is worth, against attention.
    """
    from tokenizers import Tokenizer
    from chat import TOKENIZER_PATH, prompt_ids
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    for split in ["train", "validation"]:
        kept = 0
        with open(DEMOS / f"reading_squad_{split}.jsonl") as f, open(DEMOS / f"reading_order_{split}.jsonl", "w") as out:
            for line in f:
                item = json.loads(line)
                passages = item["prefix"].split("\n", 1)[1].rstrip("\n")
                ids = prompt_ids(tokenizer, [{"role": "user", "content": order_message(item["question"], passages, "both")}])
                reply = len(tokenizer.encode(f"#### {item['answers'][0]}").ids) + 1 if split == "train" else 32
                if len(ids) + reply <= fit:
                    out.write(json.dumps({"question": item["question"], "answers": item["answers"],
                                          "passages": passages}) + "\n")
                    kept += 1
        print(f"reading order {split}: {kept:,} items fit in {fit}", flush=True)


def evaluate_reading_order(model, tokenizer, order: str, limit: int = 2000) -> dict:
    """Greedy answers to the first limit validation items of build_reading_order, with the question placed by order."""
    from chat import generate, prompt_ids
    with open(DEMOS / "reading_order_validation.jsonl") as f:
        items = [json.loads(line) for _, line in zip(range(limit), f)]
    prompts = [prompt_ids(tokenizer, [{"role": "user", "content": order_message(i["question"], i["passages"], order)}])
               for i in items]
    replies = [tokenizer.decode(r) for r in generate(model, prompts, 32, tokenizer=tokenizer)]
    outcomes = [grade(r, i["answers"]) for r, i in zip(replies, items)]
    n = len(items)
    return {**{k: round(outcomes.count(k) / n, 4) for k in REWARDS}, "n": n, "order": order}


def restate(reply: str, question: str) -> str:
    """A search reply with the question written out again after the results, just before '####'."""
    head, answer = reply.rsplit("####", 1)
    return f"{head}Question: {question}\n####{answer}"


def build_restate(reading: int = 40_000, qa_each: int = 10_000):
    """
    Writes data/qa/restate_{plain,restated}.jsonl, conversations for the restated-question test: the first reading
    demonstrations and the first relabelled TriviaQA and NQ searches (qa.py --relabel), with the replies as they are
    or with the question restated before the answer. The question-order test (24) found every model reads better with
    the question just before the answer; this tries it in the main model's own search format.
    """
    items = []
    with open(DEMOS / "reading_squad_train.jsonl") as f:
        items += [(d["question"], d["reply"]) for d in map(json.loads, (line for _, line in zip(range(reading), f)))]
    for name in ["triviaqa", "nq"]:
        with open(DEMOS / f"relabel_{name}.jsonl") as f:
            items += [(d["question"], d["reply"]) for d in map(json.loads, (line for _, line in zip(range(qa_each), f)))]
    for variant in ["plain", "restated"]:
        with open(DEMOS / f"restate_{variant}.jsonl", "w") as out:
            for question, reply in items:
                reply = restate(reply, question) if variant == "restated" else reply
                out.write(json.dumps({"messages": [{"role": "user", "content": question},
                                                   {"role": "assistant", "content": reply}]}) + "\n")
    print(f"restate test: {len(items):,} conversations per variant", flush=True)


def _demos(job: tuple[str, int, int]) -> list[dict]:
    from search import search_tool
    name, start, stop = job
    return [{"question": q, "reply": search_demo(q, answers, search_tool)}
            for q, answers in load_questions(name, "train", start, stop)]


def build_demos(chunk: int = 2_000):
    """Writes data/qa/demos_<name>.jsonl: a search demonstration for every training question, in order."""
    DEMOS.mkdir(parents=True, exist_ok=True)
    for name in ["triviaqa", "nq"]:
        n = pq.ParquetFile(FILES[(name, "train")]).metadata.num_rows
        jobs = [(name, s, min(s + chunk, n)) for s in range(0, n, chunk)]
        answered = 0
        with Pool(6) as pool, open(DEMOS / f"demos_{name}.jsonl", "w") as f:
            for demos in pool.imap(_demos, jobs):
                for d in demos:
                    f.write(json.dumps(d) + "\n")
                    answered += not d["reply"].endswith(ABSTAIN)
        print(f"{name}: {n:,} demonstrations, {answered / n:.1%} answered (the rest abstain)", flush=True)


def relabel(checkpoint: str, per_dataset: int, samples: int = 0, temperature: float = 0.6, out: str = "relabel"):
    """
    Abstention targets from the model's own answers: samples `samples` replies (with search) to each of
    `per_dataset` random training questions per dataset, plus a greedy one. A question the model gets right in at
    least half its samples gets one of its own correct replies as the target; any other gets its search call and
    results followed by '#### I don't know'. samples=0 labels by the greedy reply alone: in a 500-question pilot per
    dataset, it agreed with the majority of 8 samples at T=0.6 on 97% of questions, at a ninth of the cost. Writes
    data/qa/<out>_<name>.jsonl with the target ('reply') and the outcomes, so the threshold can be changed later
    without sampling again.
    """
    import time
    import numpy as np
    from tokenizers import Tokenizer
    from chat import generate, model_tokenizer, prompt_ids
    from evaluate import load_model
    start = time.time()
    model = load_model(checkpoint)
    tokenizer = model_tokenizer(model)
    for name in ["triviaqa", "nq"]:
        questions = load_questions(name, "train")
        picked = np.random.default_rng(0).permutation(len(questions))[:per_dataset]
        questions = [questions[i] for i in sorted(picked)]
        prompts = [prompt_ids(tokenizer, [{"role": "user", "content": q}]) for q, _ in questions]
        t0 = time.time()
        greedy = [tokenizer.decode(r) for r in generate(model, prompts, 64, tokenizer=tokenizer)]
        per_question = samples or 1  # samples=0: the greedy reply decides (answer if it's correct)
        sampled = greedy if not samples else [
            tokenizer.decode(r) for r in generate(model, [p for p in prompts for _ in range(samples)], 64,
                                                  temperature=temperature, top_k=0, tokenizer=tokenizer)]
        seconds = time.time() - t0
        counts = {"answer": 0, "greedy_correct": 0, "greedy_wrong": 0, "greedy_correct_labelled_abstain": 0,
                  "greedy_wrong_labelled_answer": 0}
        with open(DEMOS / f"{out}_{name}.jsonl", "w") as f:
            for i, (question, answers) in enumerate(questions):
                replies = sampled[i * per_question:(i + 1) * per_question]
                outcomes = [grade(r, answers) for r in replies]
                correct = [r for r, o in zip(replies, outcomes) if o == "correct"]
                if len(correct) * 2 >= per_question:
                    # the most common correct answer, as the model wrote it
                    by_answer = {}
                    for r in correct:
                        by_answer.setdefault(normalize(final_answer(r)), []).append(r)
                    reply = max(by_answer.values(), key=len)[0]
                else:
                    prefix = greedy[i].rsplit("####", 1)[0] if "####" in greedy[i] else ""
                    if not prefix.startswith('>>> search("'):
                        from search import search_tool
                        query = search_query(question)
                        prefix = f'>>> search("{query}")\n{search_tool(query)}'
                    reply = f"{prefix}#### {ABSTAIN}"
                greedy_outcome = grade(greedy[i], answers)
                answer = not reply.endswith(ABSTAIN)
                counts["answer"] += answer
                counts["greedy_correct"] += greedy_outcome == "correct"
                counts["greedy_wrong"] += greedy_outcome == "wrong"
                counts["greedy_correct_labelled_abstain"] += greedy_outcome == "correct" and not answer
                counts["greedy_wrong_labelled_answer"] += greedy_outcome == "wrong" and answer
                f.write(json.dumps({"question": question, "reply": reply, "greedy": final_answer(greedy[i]),
                                    "greedy_outcome": greedy_outcome, "sampled": [final_answer(r) for r in replies],
                                    "outcomes": outcomes}) + "\n")
        n = len(questions)
        print(f"{name}: {n:,} questions x {samples + 1} replies in {seconds / 60:.1f} min; "
              + ", ".join(f"{k} {v / n:.1%}" for k, v in counts.items()), flush=True)
    # Wall-clock time of the whole relabel, which budget.py counts toward the SFT trained on these labels
    with open(ROOT / "results/relabel.jsonl", "a") as f:
        f.write(json.dumps({"out": out, "checkpoint": checkpoint, "per_dataset": per_dataset, "samples": samples,
                            "minutes": round((time.time() - start) / 60, 1)}) + "\n")


def evaluate_qa(model, tokenizer, name: str, limit: int = 2000, max_new_tokens: int = 64) -> dict:
    """Greedy replies to the first `limit` validation questions, graded and scored with REWARDS."""
    from chat import generate, prompt_ids
    questions = load_questions(name, "validation", 0, limit or None)
    prompts = [prompt_ids(tokenizer, [{"role": "user", "content": q}]) for q, _ in questions]
    replies = [tokenizer.decode(r) for r in generate(model, prompts, max_new_tokens, tokenizer=tokenizer)]
    outcomes = [grade(r, answers) for r, (_, answers) in zip(replies, questions)]
    n = len(questions)
    rates = {k: outcomes.count(k) / n for k in REWARDS}
    # Lenient: an accepted answer appears anywhere in the model's own text (not the search results), for models
    # that don't use the #### format
    own = [re.sub(r"^(\[\d+\] .*|\(no results\))$", "", r, flags=re.M) for r in replies]
    lenient = sum(any(normalize(a) and f" {normalize(a)} " in f" {normalize(r)} " for a in answers)
                  for r, (_, answers) in zip(own, questions)) / n
    return {"score": round(sum(REWARDS[o] for o in outcomes) / n, 4),
            "score_025": round(sum(REWARDS_025[o] for o in outcomes) / n, 4),
            **{k: round(v, 4) for k, v in rates.items()}, "lenient": round(lenient, 4),
            "searched": round(sum('>>> search("' in r for r in replies) / n, 4), "n": n,
            # With the results-list tool: replies that opened a result, and those whose opened passage holds an answer
            "opened": round(sum(">>> open(" in r for r in replies) / n, 4),
            "opened_hit": round(sum(bool(m) and find_answer(m.group(1), answers) is not None for m, (_, answers) in
                                    zip((re.search(r">>> open\(\d+\)\n(\[\d+\] [^\n]*\n)", r) for r in replies),
                                        questions)) / n, 4),
            "examples": [{"question": q, "reply": r, "outcome": o}
                         for (q, _), r, o in list(zip(questions, replies, outcomes))[:5]]}


def evaluate_reading(model, tokenizer, which: str = "squad", limit: int = 2000, fit: int = 0) -> dict:
    """
    The go/no-go check: the reply is started with a search call and its results, which contain an answer, and the
    model only has to write the answer. 'squad' hands it the question's own SQuAD paragraph among 2 distractors;
    'retrieved' uses TriviaQA and NQ validation questions whose real BM25 top 3 contains an accepted answer.
    fit > 0 keeps only the items whose prompt and a 32-token reply fit in that many tokens (for 512-context bases),
    the same items for every model.
    """
    from chat import generate, prompt_ids, segments
    if which == "squad":
        with open(DEMOS / "reading_squad_validation.jsonl") as f:
            items = [json.loads(line) for _, line in zip(range(limit), f)]
    else:
        from search import search_tool
        items = []
        for name in ["triviaqa", "nq"]:
            for q, answers in load_questions(name, "validation", 0, limit):
                query = search_query(q)
                results = search_tool(query)
                if find_answer(results, answers):
                    items.append({"question": q, "answers": answers, "prefix": f'>>> search("{query}")\n{results}'})
    prompts, written = [], []
    for item in items:  # tokenized piece by piece, as training and generation tokenize tool calls and output
        ids = prompt_ids(tokenizer, [{"role": "user", "content": item["question"]}])
        flags = [0] * len(ids)
        for piece, trained in segments(item["prefix"]):
            piece_ids = tokenizer.encode(piece).ids if piece else []
            ids += piece_ids
            flags += [trained] * len(piece_ids)  # the search call is the model's, the results aren't
        prompts.append(ids)
        written.append(flags)
    if fit:
        kept = [j for j, p in enumerate(prompts) if len(p) + 32 <= fit]
        items, prompts, written = [items[j] for j in kept], [prompts[j] for j in kept], [written[j] for j in kept]
    replies = [tokenizer.decode(r) for r in generate(model, prompts, 32, tokenizer=tokenizer, prompt_written=written)]
    outcomes = [grade(r, item["answers"]) for r, item in zip(replies, items)]
    n = len(items)
    return {**{k: round(outcomes.count(k) / n, 4) for k in REWARDS}, "n": n,
            "examples": [{"question": i["question"], "answers": i["answers"][:3], "reply": r, "outcome": o}
                         for i, r, o in list(zip(items, replies, outcomes))[:5]]}


def build_reading_more(skip: int = 20_000):
    """
    Writes data/qa/reading-pilot.jsonl ({"messages": [...]}) for prepare_sft.py --messages: the search demonstrations
    (build_demos) after the first `skip` of each dataset, which sft-v3 used: every one that answers from results
    containing an accepted answer, and as many abstaining ones (fewer when the dataset runs out).
    """
    ABSTAIN_END = f"#### {ABSTAIN}"
    with open(DEMOS / "reading-pilot.jsonl", "w") as out:
        for name in ["triviaqa", "nq"]:
            with open(DEMOS / f"demos_{name}.jsonl") as f:
                rows = [json.loads(line) for line in f][skip:]
            answering = [r for r in rows if not r["reply"].endswith(ABSTAIN_END)]
            abstaining = [r for r in rows if r["reply"].endswith(ABSTAIN_END)][:len(answering)]
            for r in answering + abstaining:
                out.write(json.dumps({"messages": [{"role": "user", "content": r["question"]},
                                                   {"role": "assistant", "content": r["reply"]}]}) + "\n")
            print(f"{name}: {len(answering):,} answering, {len(abstaining):,} abstaining", flush=True)


def list_demo(question: str, answers: list[str]) -> str:
    """
    A reply with the results-list tool: answer from the list when a snippet shows an accepted answer; otherwise open the
    first result whose passage holds one and answer from it; otherwise abstain.
    """
    from search import list_results, open_tool, search_list_tool, snippet
    query = search_query(question)
    listing = search_list_tool(query)
    head = f'>>> search("{query}")\n{listing}'
    results = list_results(query)
    for title, text, _ in results:
        if (answer := find_answer(f"{title}: {snippet(text, query)}", answers)):
            return f"{head}#### {answer}"
    for k, (title, text, _) in enumerate(results, 1):
        if find_answer(f"{title}: {text}", answers):
            opened = open_tool(query, k)
            return f"{head}>>> open({k})\n{opened}#### {find_answer(opened, answers)}"
    return f"{head}#### {ABSTAIN}"


def list_demo_v2(question: str, answers: list[str]) -> str:
    """
    Open, read, decide: always open a result first, the first whose snippet shows an accepted answer or else the top
    one; answer if its passage holds one; otherwise open the next result in order and answer from it if it does;
    otherwise abstain. Checking what's opened is part of every reply, unlike list_demo, where opening meant answering.
    """
    from search import list_results, open_tool, search_list_tool, snippet
    query = search_query(question)
    reply = f'>>> search("{query}")\n{search_list_tool(query)}'
    results = list_results(query)
    if not results:
        return f"{reply}#### {ABSTAIN}"
    shown = [k for k, (title, text, _) in enumerate(results, 1) if find_answer(f"{title}: {snippet(text, query)}", answers)]
    first = shown[0] if shown else 1
    second = next((k for k in range(1, len(results) + 1) if k != first), None)
    for k in [first, second]:
        if k is None:
            break
        opened = open_tool(query, k)
        reply += f">>> open({k})\n{opened}"
        if (answer := find_answer(opened, answers)):
            return f"{reply}#### {answer}"
    return f"{reply}#### {ABSTAIN}"


def _list_demos(job: tuple[str, int, int, int]) -> list[dict]:
    name, start, stop, version = job
    make = list_demo_v2 if version == 2 else list_demo
    return [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": make(q, answers)}]}
            for q, answers in load_questions(name, "train", start, stop)]


def build_list_demos(skip: int = 20_000, per_dataset: int = 57_500, chunk: int = 2_500, version: int = 1):
    """Writes data/qa/list-demos.jsonl (version 2: list-demos-v2.jsonl, list_demo_v2): results-list demonstrations for
    the training questions after the first `skip` of each dataset (sft-v3 used those), per_dataset of each."""
    jobs = [(name, s, min(s + chunk, skip + per_dataset), version) for name in ["triviaqa", "nq"]
            for s in range(skip, skip + per_dataset, chunk)]
    kinds = {"list": 0, "open": 0, "abstain": 0}
    out = "list-demos.jsonl" if version == 1 else f"list-demos-v{version}.jsonl"
    with Pool(3) as pool, open(DEMOS / out, "w") as f:  # 3 workers: the CPU is shared
        for demos in pool.imap(_list_demos, jobs):
            for d in demos:
                reply = d["messages"][1]["content"]
                kinds["abstain" if reply.endswith(ABSTAIN) else "open" if ">>> open(" in reply else "list"] += 1
                f.write(json.dumps(d) + "\n")
    print(f"results-list demonstrations: {kinds}", flush=True)


def recall(limit: int):
    """How often an accepted answer appears in BM25's top k passages, searching with the question."""
    from search import Searcher, format_results
    searcher = Searcher()
    for name in ["triviaqa", "nq"]:
        questions = load_questions(name, "validation", 0, limit)
        hits = {k: 0 for k in [1, 3, 5, 20]}
        for question, answers in questions:
            results = searcher(search_query(question), 20)
            for k in hits:
                hits[k] += find_answer(format_results(results[:k]), answers) is not None
        print(name, f"n={len(questions)}", " ".join(f"top-{k} {v / len(questions):.1%}" for k, v in hits.items()),
              flush=True)


if __name__ == "__main__":
    args = dict(a.removeprefix("--").split("=", 1) if "=" in a else (a.removeprefix("--"), "") for a in sys.argv[1:])
    if "recall" in args:
        recall(int(args.get("limit", 2000)))
    if "demos" in args:
        build_demos()
    if "list_demos" in args:  # the results-list search tool's demonstrations (--list_demos=2: open, read, decide)
        build_list_demos(version=int(args["list_demos"] or 1))
    if "reading_more" in args:  # the extra reading SFT's data, from the search demonstrations sft-v3 didn't use
        build_reading_more()
    if "reading" in args:
        build_reading()
    if "restate" in args:
        build_restate()
    if "reading_order" in args:
        build_reading_order()
    if "relabel" in args:
        relabel(args["relabel"], int(args.get("per_dataset", 25_000)), int(args.get("samples", 0)),
                float(args.get("temperature", 0.6)), args.get("out", "relabel"))
