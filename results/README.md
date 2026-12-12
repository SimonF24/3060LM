# Results data

Machine-readable records behind [RESULTS.md](../RESULTS.md), one JSON object per line, appended by the scripts in
`3060lm/` as runs finish. A name that appears twice was rerun; the last record is the current one.

| File | Written by | One record per |
|---|---|---|
| `pretrain.jsonl` | `train.py` | pretraining run: full config, val BPB per source, tokens, tokens/s, peak memory |
| `benchmarks.jsonl` | `evaluate.py`, `chat.py` | checkpoint scored on HellaSwag, PIQA and ARC (accuracy, acc_norm, acc_pmi, standard errors), with `--bpb` its val BPB; or math accuracy from `chat.py --gsm8k --svamp` |
| `downstream.jsonl` | `downstream.py` | pretraining run judged after a short SFT: chat val loss, GSM8K, SVAMP, SQuAD reading |
| `sft.jsonl` | `sft.py` | SFT run: config, val loss before and after, end-of-run benchmarks, training minutes |
| `rl.jsonl` | `rl.py` | RL run: config, final and periodic evals, training minutes |
| `relabel.jsonl` | `qa.py --relabel` | relabelling run: source checkpoint, questions, GPU minutes |
| `posttrain.jsonl` | `posteval.py` | chat checkpoint's full table: GSM8K, SVAMP, reading, TriviaQA, NQ, chat val loss, benchmarks |
| `targetval.jsonl` | `targetval.py` | base checkpoint: val BPB on general sources and on target text (GSM8K and MBPP training solutions, python-edu docstring functions) |
| `reading_order.jsonl` | the question-order test (RESULTS.md, 24) | model and question order: SQuAD reading outcomes |
| `credit_study.jsonl` | the `*_study.py` credit diagnostics, `distill_screen.py` | one diagnostic of token-level credit for RL |
| `credit_rl.jsonl` | one-off scoring of saved checkpoints | checkpoint from the token-level credit RL runs: GSM8K and SVAMP |
| `detect_eval.jsonl` | `detect_eval.py` | checkpoint scored on finding planted bugs |
| `llm_study.jsonl` | `llm_study.py` | credit checks with a larger local model |
| `selfcritique_scaling.jsonl` | `selfcritique_scaling.py` | self-judged credit for one SmolLM2 size |
| `query_study.jsonl` | `query_study.py` | how often search finds the answer, by query and depth |
| `open_study.jsonl` | `open_study.py` | results-list search compared with whole passages |

`budget.py` reads `sft.jsonl`, `rl.jsonl` and `relabel.jsonl` to total a checkpoint's post-training time.
