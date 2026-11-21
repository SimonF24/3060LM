# 3060LM

The goal of this repo is to train the best language model possible on a home desktop with a single NVIDIA RTX 3060,
with two fixed GPU-time budgets: **24 hours of pretraining**, then **24 hours of post-training** (every stage after the
pretrained checkpoint: chat SFT, math SFT and RL), counting training time but not evaluation. Inspiration includes <a href="https://github.com/karpathy/nanochat/tree/master">nanochat</a>, <a href="https://github.com/KellerJordan/modded-nanogpt">the NanoGPT speedrun</a>, and <a href="https://github.com/openai/parameter-golf/">OpenAI Parameter Golf</a>.

The target is a small general-purpose chat model with a STEM bent, chosen because math and code give us tasks where answers can be checked automatically during RL post-training.

The original pipeline was written by hand and is kept on the [`simon`](../../tree/simon) branch. Since then, experiments have been run with Claude Code, starting from that hand-written model as the baseline and measuring every change against it.

## Status

**The current model is rl-abstain-v3** (the third model): GSM8K 40.4%, SVAMP 55.1%, with a Python tool for math and a
Wikipedia search tool. On TriviaQA it answers 7.5% correctly from its own searches, 4.9% wrongly, and says "I don't
know" to the rest, so when it answers it's right 60% of the time. GPU time in it (`python budget.py rl-abstain-v3`):

| Stage | Run | GPU time |
|---|---|---:|
| Pretraining: 16×640, tokenizer v2, web/ClimbMix/FineMath/Python mix, mid-training for the last 20% | long-640 | 24.0 h of 24 h |
| Combined SFT (chat, TinyGSM 12 of 17 shards, SQuAD reading, search demos) | sft-v3 | 14.0 h |
| Math RL (includes periodic evals) | rl-v3 | 4.1 h |
| Relabelling 50k TriviaQA/NQ questions with rl-v3's own answers | | 2.0 h |
| Abstention SFT on those labels, with chat and TinyGSM replay | sft-abstain-v3 | 0.7 h |
| Short math RL (150 steps) | rl-abstain-v3 | 0.6 h |
| Post-training total | | 21.4 h of 24 h |

Development compute isn't in these numbers: for the first two models, 58.4 GPU-hours of speedruns, probes and
distillation runs; the first post-trained model (rl-curriculum, 21.0 h) and its branches (6.1 h); 2.6 h of reading and
QA RL tests for the second model; and roughly 12 h of evaluation, profiling and analysis. The second model's own
pipeline took 48 h (long-704 and rl-abstain). The third model's base came from 44 GPU-hours of test runs (data mixes,
tokenizer, recurrent models, model size, mid-training: 37.4 h of pretraining and 6.7 h of short SFTs), plus their
evaluations.

The third model's pretraining (16×640, 84M parameters, 2.94B tokens) reached 1.0161 bits per byte on the older
FineWeb-Edu/FineMath score, against 0.9838 for the second model's base (16×704, 101M parameters, 2.15B tokens), because
it trains on more code and ClimbMix: 0.73 against 1.24 on Python, with the log-probability benchmarks level (HellaSwag
31.4%, PIQA 62.1%, ARC-Easy 46.2%, ARC-Challenge 24.5%, length-normalized).

Chat fine-tuning (SFT, 3.8 hours) took masked val loss from 2.218 to 1.477. The model follows the chat format
and writes fluent replies, but facts and arithmetic are often wrong, and GSM8K is 0% (1.3% when the last number is
taken as the answer). A short math stage with calculator calls taught the `#### N` format and tool use, which gives
GSM8K 1.8% and SVAMP 2.9%, but the model still mostly sets up the wrong calculations. RL (2.5 hours) then raised GSM8K to 3.9% and
held-out SVAMP to 12.5%, mostly by making replies finish instead of looping. SFT on 109M tokens of TinyGSM's Python
solutions, with a sandboxed Python tool, then reached GSM8K 10.9% and SVAMP 26.6% without RL, and RL
from there reached GSM8K 16.6% and SVAMP 29.5%.

A search and abstention stage (BM25 over 21M Wikipedia passages, then RL rewarding correct answers, penalizing wrong
ones and giving 0 for "I don't know") cut confident wrong answers on TriviaQA from about 100% to 1.8%, but only by
abstaining on nearly everything: at 101M parameters the model finds the answer in its retrieved passages only about
9% of the time, so it never becomes worth answering. Math kept improving alongside it (SVAMP 51.6%).

A second post-training run from the same base (one combined SFT with SQuAD reading and 12 TinyGSM shards, then math
RL, 19.4 h) reached GSM8K 41.2% and SVAMP 57.5%, extracts answers from a handed paragraph 37% of the time, and answers
12.8% of TriviaQA correctly from its own searches, at the cost of more wrong factual answers (28.2%) and a 0.06 higher
chat loss.

An abstention stage then fixed most of those wrong answers. rl-v2 answered 50k training questions itself; the ones it
got right kept its answer as the SFT target and the rest got "I don't know". After that SFT and a short math RL to win
back the math, wrong TriviaQA answers fall from 28.2% to 7.8% for 5.3 points fewer correct ones, the QA scores rise
from -0.15 and -0.22 to about zero, and math is within 0.4 (GSM8K) and 1.7 (SVAMP) points of rl-v2. This is
rl-abstain, the second model.

The third model repeats that post-training on a new base: a retrained tokenizer, a mix with ClimbMix and Python, the
16×640 shape, and task-like data in the last 20% of pretraining. Math is the same (GSM8K 40.4% vs 40.8%), QA is better
at every stage (fewer wrong answers for as many correct ones; the first positive TriviaQA score for a final model),
and post-training took 21.4 h instead of 24.0 h. This is rl-abstain-v3, the current model.

Distilling from SmolLM2-360M or -1.7B loses to direct training at the same 45-minute budget (1.2529 and 1.4247
vs 1.1883 BPB), because the teacher's forward passes leave the student with 31% and 12% of the tokens.

The recipe came from 45-minute speedruns, which took the score from a baseline of 1.3709 to **1.1732** (lower is better):

| Change | Weighted BPB |
|---|---:|
| Baseline: original model and recipe | 1.3709 |
| `torch.compile` | 1.3274 |
| LR schedule (gain unproven, within noise) | about 1.32 |
| Effective batch 32×512 | 1.2809 |
| Effective batch 64×512, peak LR 1e-3 | 1.2604 |
| Muon on hidden layers (average of 2 seeds) | 1.2305 |
| QK-norm (average of 2 seeds) | 1.2217 |
| ReLU² replaces SwiGLU (average of 2 seeds) | 1.2165 |
| Effective batch schedule (average of 2 seeds) | 1.2086 |
| Sampled softmax for the first 70% (average of 2 seeds) | 1.1919 |
| Sampled softmax until 85% (average of 2 seeds) | 1.1882 |
| Value residual (average of 2 seeds) | 1.1765 |
| Batched Muon: the same update, 1.7x faster (one run; free speed) | 1.1732 |

See [RESULTS.md](RESULTS.md) for every run, including the ones that didn't help, and `results.jsonl` for full configs and metrics.

[RESEARCH.md](RESEARCH.md) has the experiment backlog, the plans for long runs and RL, and notes on related work.

## How Experiments Work

Each experiment trains for a fixed **45 minutes** of wall-clock time, so speedups count toward the score, then reports its score on fixed held-out text.

- **Score:** weighted bits per byte (BPB) on the first 2M tokens of each source's validation set at 512 context, weighted 70% FineWeb-Edu and 30% FineMath. BPB stays comparable if the tokenizer changes, which raw loss doesn't.
- **Noise:** the same recipe with a different seed moved the score by 0.0061, so a single-run gain under 0.01 isn't treated as real without a repeat. That margin is a rough estimate from one pair of runs.
- **Limitation:** 45 minutes is only about 100M tokens, which favors whatever learns fastest early on. Model size in particular shouldn't be chosen from these scores alone, so the top recipes will get a longer check before the final run.

## Current Recipe

- **Model:** 12 layers, 512 dimensions, 8 heads and 48.2M parameters, with RoPE, ReLU² MLPs, RMSNorm, QK-norm and tied embeddings.
- **Optimizers:** Muon (LR 1e-3) on the hidden-layer weights, AdamW (LR 1e-3) on the embeddings and norm scales.
- **Schedule:** 200-step warmup, then a linear decay to zero over the last 40% of the time budget.
- **Batch:** effective 32×512, then 64×512 at 40% of the budget and 128×512 at 70%, as 16×512 with accumulation.

## Dataset

Experiments use a mix of general educational web text and math, sampled 70/30:

| Source | Train tokens used by speedruns |
|---|---:|
| <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">FineWeb-Edu</a> | 770M |
| <a href="https://huggingface.co/datasets/HuggingFaceTB/finemath">FineMath-4+</a> | 306M |

The first 5,000 documents of each source are held out for validation. Text is tokenized with a custom 32k BPE tokenizer that puts each digit in its own token, which is intended to help with arithmetic.

The project originally used the <a href="https://huggingface.co/datasets/armanc/scientific_papers">scientific papers</a> dataset (arXiv and PubMed). It moved to this mix to better suit a general chat model and RL on math.

## Setup

Requires Python 3.12 and a CUDA GPU. `torch.compile` also needs the Python headers (`sudo apt install python3.12-dev` on Ubuntu).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd 3060lm

python download_data.py  # speedrun shards, about 3 GB (--all fetches about 10 GB for the final run)
python prepare_data.py   # trains the tokenizer, tokenizes every shard on disk

python train.py --name=my-run --compile=true --warmup_steps=200 --warmdown_frac=0.4 --beta2=0.95 \
    --batch_size=16 '--accum_schedule=[[0,2],[0.4,4],[0.7,8]]' --lr=1e-3 --muon_lr=1e-3 --qk_norm=true --activation=relu2 \
    --sampled_k=2048 --sampled_until=0.85 --value_residual=true
```

Any field of `Config` in `train.py` can be set with `--field=value`. Results are appended to `results.jsonl`, and logs and the final model go to `training_runs/<name>/`.

Chat fine-tuning (SFT) uses smol-smoltalk plus GSM8K's training split, at 1024 context, with loss only on the assistant's replies.
A second, short stage trains on GSM8K with its `<<48/2=24>>` annotations as calculator calls: the model writes `<<48/2=`,
generation appends `24>>`, and that inserted part isn't trained on. SVAMP (all 1,000 problems, never trained on)
checks math beyond GSM8K's style:

```bash
python prepare_sft.py                        # tokenizes and packs data/sft/ (needs data/raw/smol-smoltalk and data/raw/gsm8k)
python sft.py --name=sft-704                 # from training_runs/long-704/final.pt, results go to sft_results.jsonl
python prepare_sft.py --out=sft-math --calculator=1 --gsm8k_repeats=3 --smoltalk_groups=10   # math stage data
python sft.py --name=sft-math --init=../training_runs/sft-704/final.pt --data_dir=../data/sft-math \
    --grad_accum=4 --lr=1e-4 --muon_lr=1e-4 --warmup_steps=30   # math stage: GSM8K with calculator calls
python chat.py ../training_runs/sft-math/final.pt                   # chat in the terminal
python chat.py ../training_runs/sft-math/final.pt --gsm8k --svamp   # math accuracy, with the calculator
python prepare_sft.py --out=sft-tinygsm --tinygsm_shards=1 --gsm8k_repeats=0 --smoltalk_groups=20   # TinyGSM, Python tool
python sft.py --name=sft-tinygsm --init=../training_runs/sft-704/final.pt --data_dir=../data/sft-tinygsm
python rl.py --name=rl-math --problems=32   # RL on GSM8K train from sft-math, results go to rl_results.jsonl
```

Distillation from a Hugging Face teacher (its forward passes count against the time budget). The data has to use the
teacher's tokenizer:

```bash
python prepare_data.py --speedrun-shards --tokenizer=data/teachers/SmolLM2-360M/tokenizer.json --out=data/tokenized-smollm2
python train.py --name=distill-360m <recipe flags without sampled_k> --data_dir=../data/tokenized-smollm2 --vocab_size=49152 \
    --teacher=data/teachers/SmolLM2-360M --distill_alpha=0.5 --batch_size=8 '--accum_schedule=[[0,4],[0.4,8],[0.7,16]]'
```

## Project Structure

```
3060lm/
├── download_data.py  - Download pretraining dataset shards
├── prepare_data.py   - Train the tokenizer and tokenize the pretraining data
├── model.py          - Model architecture, with experiment flags
├── train.py          - Pretraining harness and BPB evaluation
├── evaluate.py       - HellaSwag, PIQA and ARC benchmarks for a checkpoint
├── prepare_sft.py    - Tokenize and pack the chat fine-tuning data
├── sft.py            - Chat fine-tuning
├── chat.py           - Chat format, tools, cached generation, terminal chat and math evals
├── pytool.py         - Restricted Python executor for the Python tool
└── rl.py             - RL with verifiable rewards on GSM8K
```

The original arXiv/PubMed pipeline (EDA notebook, preprocessing, tokenizer, data loader and training loop) is on the
`simon` branch.

## Roadmap

1. ~~**Choose model size and shape**~~: 16×704, with LR checked at that size.
2. ~~**Final pretraining run**~~: 24 hours, 0.9838 BPB.
3. ~~**Chat fine-tuning (SFT)**~~: chat format and calculator calls learned; GSM8K 1.8%, SVAMP 2.9%.
4. ~~**RL with verifiable rewards**~~: after TinyGSM SFT with a Python tool, GSM8K 16.6%, SVAMP 29.5%.
5. ~~**RL with search and abstention (exploratory)**~~: confident wrong answers fell from about 100% to 1.8%, but only by abstaining on nearly everything; at 101M parameters the model finds the answer in its passages about 9% of the time.
6. ~~**Second model**~~: one combined SFT with reading and 12 TinyGSM shards, then math RL: GSM8K 41.2%, SVAMP 57.5%, and search answers 12.8% of TriviaQA correctly.
7. ~~**Fewer wrong factual answers**~~: SFT on the model's own answers (kept when right, "I don't know" when wrong), then a short math RL: wrong TriviaQA answers 28.2% → 7.8%, correct 12.8% → 7.5%, math about unchanged.
8. ~~**Third model**~~: retrained tokenizer, ClimbMix and Python in the mix, 16×640, mid-training, then the second
   model's post-training: math the same (GSM8K 40.4%), fewer wrong factual answers (TriviaQA 4.9%, 60% precision), in
   21.4 h of post-training.
9. **Next:** variants of the third model's post-training from its saved stages (abstention replay inside math RL, more
   TinyGSM), and better reading, which still limits correct factual answers. The steps are in
   [RESEARCH.md](RESEARCH.md#backlog).

## System Specs

CPU: AMD Ryzen 5 3600  
GPU: NVIDIA GeForce RTX 3060 (12 GB)  
RAM: 32 GB (4 x TEAMGROUP-UD4-3200), with 24 GB given to WSL2 (`memory=24GB` in `.wslconfig`; the default is half)  
SSD: SPCC M.2 PCIe SSD (2 TB)
