# 3060LM

The goal of this repo is to train the best language model possible on a home desktop with a single NVIDIA RTX 3060
(12 GB), with two fixed time budgets: **24 hours of pretraining**, then **24 hours of post-training**. Both are wall-clock
time while a training process runs, so a step slowed by other work on the machine costs its full time. The
post-training budget covers every stage after the pretrained checkpoint (SFT, RL, and the generation used to build
training labels), including each process's startup and the evaluations built into those runs, but not an evaluation
before the first training step, separate evaluation afterwards, idle time between stages, or steps lost to a crash
after the last checkpoint.
Inspiration includes <a href="https://github.com/karpathy/nanochat/tree/master">nanochat</a>,
<a href="https://github.com/KellerJordan/modded-nanogpt">the NanoGPT speedrun</a>, and
<a href="https://github.com/openai/parameter-golf/">OpenAI Parameter Golf</a>.

The target is a small chat model with a STEM bent, chosen because math and code give tasks whose answers can be
checked automatically, for RL with verifiable rewards. The model uses two tools: a sandboxed Python interpreter for
math and a search over 21M Wikipedia passages for factual questions, where it's trained to say "I don't know" rather
than guess.

The original pipeline was written by hand and is kept on the [`simon`](../../tree/simon) branch. Since then,
experiments have been run with Claude Code, starting from that hand-written model as the baseline and measuring every
change against it. Every run, including the ones that didn't help, is in [RESULTS.md](RESULTS.md).

## Results

**The final model for the 24 + 24 hour setting is rl-vote-read-r1-v4** (`training_runs/current/final.pt`), an 84M-parameter model. It solves
grade-school math by writing Python that a sandboxed tool runs: GSM8K 44.1%, and 59.0% on SVAMP, which it never trains
on. For factual questions it searches Wikipedia and is trained to say "I don't know" when unsure: on TriviaQA it
answers 12.5% correctly and 6.3% wrongly, so it's right 66% of the time it answers. A majority vote over 16 samples
reaches 49.9% on GSM8K and 62.3% on SVAMP (reported separately since it's test-time compute).

| | Model 1 (rl-curriculum) | Model 2 (rl-abstain) | Model 3 (rl-abstain-v3) | Model 3, short recipe + 2 vote rounds (rl-vote-r2-50-v3) | Model 3 + reading SFT, 1 vote round (rl-vote-read-r1-v3) | **Model 4: new base, same recipe (rl-vote-read-r1-v4)** |
|---|---:|---:|---:|---:|---:|---:|
| Parameters, pretraining tokens | 101M, 2.15B | 101M, 2.15B | 84M, 2.94B | 84M, 2.94B | 84M, 2.94B | 84M, 2.88B |
| GSM8K (test, with the Python tool) | 33.6% | 40.8% | 40.4% | 40.7% | 39.7% | **44.1%** |
| SVAMP (all 1,000, never trained on) | 51.6% | 55.8% | 55.1% | 57.2% | 56.6% | **59.0%** |
| TriviaQA with search: correct / wrong | 0.0 / 0.8% | 7.5 / 7.8% | 7.5 / 4.9% | 8.1 / **3.9%** | 10.2 / 4.5% | **12.5** / 6.3% |
| Precision when answering TriviaQA | | 49% | 60% | 68% | **69%** | 66% |
| TriviaQA score (+1 / 0 / -1) | -0.008 | -0.003 | +0.026 | +0.043 | +0.058 | **+0.062** |
| HumanEval / MBPP (pass@1) | | 0.6 / 2.0% | 4.9 / 4.6% | 5.5 / 3.8% | 5.5 / 4.4% | **6.1 / 5.0%** |
| Post-training time | 21.0 h | 24.0 h | 21.4 h | 20.2 h | 20.7 h | **19.5 h** |

The third model's recipe was shortened (its first math RL dropped, relabelling with the SFT model: 3.9 h less for the
same results) and then extended with majority-vote distillation: the model samples 8 answers to 16k training
questions, an SFT on replies that agree with the majority (no gold answers used), then math RL, which beats the same
RL without the vote data by 1.7 GSM8K points. The current model adds a reading SFT before all of that: 115k search
demonstrations no earlier stage used, answering where the real search results contain the answer and abstaining
where they don't. It answers more factual questions correctly at the same precision (TriviaQA 10.2% against 8.1%),
with math within noise; it's more cautious when handed a paragraph that holds the answer (SQuAD: 11.6% correct,
83% abstaining). The fourth model runs that recipe unchanged on a new base, pretrained with TinyGSM problems no
post-training set uses (15% of the data from 60% of the run, 25% in a shorter 20% warmdown), NorMuon and a free value
residual: 4.4 GSM8K points better (2.3 standard errors), 2.4 on SVAMP, with every post-training stage ahead of the third
model's, and 1.2 h quicker. Its general text BPB is 0.014 worse, since TinyGSM displaces web text late in pretraining;
the multiple-choice benchmarks are within a standard error.

The math relies on TinyGSM, 12M grade-school problems with Python solutions written by GPT-3.5, used for SFT after
10-gram decontamination against GSM8K test and SVAMP. That borrowed data is the biggest single source of the math
score (GSM8K 1.8% with GSM8K's own solutions and a calculator, 10.9% after TinyGSM SFT, 41% after more TinyGSM and RL).

Training time in the current model (`python budget.py rl-vote-read-r1-v4`):

| Stage | Run | Time |
|---|---|---:|
| Pretraining: 16×640, retrained tokenizer, web/ClimbMix/FineMath/Python mix, task-like data in the last 20%, TinyGSM shards 13-14 from 60%, NorMuon | long-640-v4 | 24.0 h of 24 h |
| Combined SFT (chat, TinyGSM 12 of 17 shards, SQuAD reading, search demonstrations) | sft-v4 | 14.3 h |
| Reading SFT: 115k unused search demonstrations, with TinyGSM and chat replay | sft-readpilot-v4 | 1.1 h |
| Labelling 50k TriviaQA/NQ questions with its own answers | | 1.5 h |
| Abstention SFT on those labels, with chat and TinyGSM replay | sft-abstain-read-v4 | 0.7 h |
| Math RL (GRPO-style, 150 steps, includes periodic evals) | rl-abstain-read-v4 | 0.7 h |
| Majority vote: 8 samples for each of 16k training questions | | 0.7 h |
| SFT on the majority-agreeing replies, with QA and chat replay | sft-vote-read-r1-v4 | 0.1 h |
| Math RL (100 steps) | rl-vote-read-r1-v4 | 0.5 h |
| Post-training total | | 19.5 h of 24 h |

Development compute isn't in these numbers: about 100 GPU-hours of speedruns, probes and test runs; the first two
models (69 h, sharing one pretraining run); about 19 h of post-training branches and variants; and roughly 20 h of
evaluation and profiling.

### Against published small models

Base models on the same four benchmarks, all scored by this repo's own code (`evaluate.py`; `refeval.py` runs
Hugging Face models through it with their own tokenizers), acc_norm:

| Model | Parameters | Training tokens | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|---:|---:|
| **Model 3 base (long-640), 24 h on one RTX 3060** | **84M** | **2.9B** | 31.4% | **62.1%** | **46.2%** | **24.5%** |
| Model 2 base (long-704) | 101M | 2.2B | 31.0% | 61.7% | 45.9% | 23.5% |
| GPT-2 small | 124M | undisclosed (WebText) | **31.7%** | 61.9% | 40.5% | 22.4% |
| Pythia-160M | 162M | 300B | 30.5% | 58.4% | 38.4% | 23.2% |
| SmolLM2-135M | 135M | 2T | 43.8% | 68.8% | 58.2% | 29.2% |
| SmolLM2-360M | 362M | 4T | 56.4% | 72.5% | 67.5% | 37.6% |

Standard errors are about 0.5 points on HellaSwag, 1.1 on PIQA, 1.0 on ARC-Easy and 1.2 on ARC-Challenge. The base
matches GPT-2 small and beats Pythia-160M (100 times the tokens) with fewer parameters, and is ahead of both on ARC,
which the math- and education-heavy data mix favors. Current small models trained on trillions of tokens, like
SmolLM2, are well ahead: that gap is data volume, which a 24-hour budget on one consumer GPU can't close.

### What worked

- **A 45-minute speedrun harness** for pretraining changes, scored in bits per byte on fixed held-out text: from a
  baseline of 1.3709 to 1.1732, through Muon, QK-norm, ReLU², batch-size schedules, sampled softmax for most of the
  run, value residuals and a batched Muon implementation 1.7x faster than PyTorch's (table below).
- **Tools over memorization for math.** Writing Python for a sandboxed interpreter, learned from TinyGSM, took GSM8K
  from about 2% to 35-36% after SFT; RL adds 5-6 points on top.
- **Abstention from the model's own answers.** The model answers 50k training questions with search; the ones it gets
  right keep its answer as the target and the rest get "I don't know". After SFT on these, wrong TriviaQA answers fall
  from 23-28% to 3-4% while correct ones fall by only about half, so the model learned which questions it can answer
  rather than abstaining at random (wrong answers rise to 5-8% after the final math RL).
- **A better base for the third model:** a tokenizer retrained with code (14% fewer tokens on Python), ClimbMix and
  Python in the mix, and task-like data in the last 20% of pretraining (mid-training). Math stayed level, factual QA
  improved at every stage, and post-training took 2.6 h less.
- **Short RL, SFT before RL.** Math RL's gain comes in its first 50 steps, and SFT applied after RL undoes most of it
  (GSM8K 41.2% to 35.3% after the abstention SFT, recovered by more RL). Ordering every SFT before an RL stage and
  stopping RL early cut post-training from 21.4 h to 17.5 h with the same results.
- **Majority-vote distillation.** The model samples 8 replies to 16k training questions, and an SFT on replies that
  agree with the majority answer (no gold answers used), followed by RL, beats the same RL without it by 1.7 GSM8K
  points; a second round adds 3.6 points of SVAMP and the best factual QA so far.

### What didn't

- **RL for search alone** collapsed into always abstaining: at this size the model couldn't find answers in passages
  it retrieved (9% of the time), so answering never paid. Reading practice (SQuAD) before search fixed part of it.
- **Better use of each RL batch:** DAPO's dynamic sampling (only groups whose replies disagree) and several clipped
  updates per batch (PPO with clip-higher) both land within noise of plain GRPO, at 2.3-2.7x the time.
- **Self-play (a planted-bug game):** trained to find and fix one-line bugs planted in its own correct programs, the
  model goes from 27% to 72% on held-out boards, but repairs its own real mistakes no more often (2%) and math doesn't
  improve.
- **Token-level credit in RL** (telling the model which tokens of a wrong reply were wrong). The model's own
  log-probs with the worked solution in context mostly measure style and collapsed RL; Monte Carlo values find planted
  bugs (88-96%) but don't improve RL; Gemma-2-9B, told the answer, fixes our model's wrong programs in one or two
  lines, but training on 400 such fixes is within noise of controls for 1.7 h of budget, and our model can't learn to
  rework its own attempts.
- **Distillation** from SmolLM2-360M and -1.7B lost to direct training at equal time: the teacher's forward passes
  leave the student a third of the tokens or fewer.
- **Recurrent and linear-attention models** (Mamba-2-style, Gated DeltaNet, hybrids) train at 31-40k tokens/s against
  attention's 58k at our context lengths, are behind at equal tokens, and recall less from a passage.
- **Smaller changes:** untied embeddings, looped layers, a 16×704 model in place of 16×640, and 1024-token context
  without task-like data all lost or tied at equal time.
- **Supervised abstention replay inside math RL** (one stage instead of three) kept abstention but answered fewer
  factual questions correctly and got more reading questions wrong, at every replay weight: replay trains at RL's
  small learning rate, and only the separate abstention SFT moved the model far enough.
- **More RL or more data for math:** RL's GSM8K gain comes in the first 50 steps; 400 steps, a 3x larger problem pool,
  code output prediction as a second task, and 2.5 h more TinyGSM SFT all tied.
- **RL for reading:** rewarding correct answers on passages that contain them only moved how often the model answers.
  At -1 for a wrong answer it answers less at higher precision; at -0.5, TriviaQA correct nearly doubles (14.8%) but
  so do wrong answers (14.7%). Every variant sits on one risk-coverage curve, so reading skill itself didn't change.
- **Richer cross-layer value paths:** mixing every earlier layer's attention values is 20% slower and the model uses
  only layer 0's; unconstraining value residual's two weights per head gains 0.002 BPB at no cost (below the margin,
  a candidate for the next base).

### How experiments are judged

- **Equal time, not equal steps:** pretraining comparisons run for the same wall-clock time, so slower ideas pay for
  it (architectures with unoptimized kernels were also compared at equal tokens, to separate speed from quality).
- **Noise first:** seeds move the pretraining score by 0.006 at 45 minutes and 0.003 at 3 hours, so smaller single-run
  gains need a repeat. Benchmarks are reported with standard errors.
- **Downstream checks:** short-run pretraining scores didn't predict benchmark gains, so base-model changes are also
  judged after a short SFT, on GSM8K, SVAMP and SQuAD reading.
- **Budget accounting:** `budget.py` sums the training time along a checkpoint's whole lineage, so a variant started from a
  saved stage can't quietly exceed 24 hours.
  Runs before November 23, 2026 (including sft-v3, the current model's first stage) started the clock at the first
  training step, leaving out startup: a minute or two per stage. Pretraining counts startup with
  `--count_startup=true`, off by default so speedruns stay comparable with earlier ones.

## Speedruns

Pretraining changes are tested in **45-minute** runs of a 12×512 model (48M parameters), scored in bits per byte (BPB)
on the first 2M tokens of each source's validation set at 512 context, weighted 70% FineWeb-Edu and 30% FineMath. BPB
stays comparable when the tokenizer changes, which raw loss doesn't. Because the budget is wall-clock time, speedups
count toward the score. 45 minutes is only about 160M tokens, which favors whatever learns fastest early on, so model
size, data mix and mid-training were decided on 3-hour runs and a short downstream SFT instead.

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


### Hardware utilization

The 24-hour run (long-640: 84M parameters, 62.9M of them in the layers' matrices) averaged 34.0k tokens/s. A training
token costs 6 FLOPs per matrix parameter plus attention: about 450 MFLOPs at 512 context with the sampled softmax
(targets plus 2,048 random vocabulary rows) and 629 MFLOPs at 1,024 context with the full softmax, 477 averaged over
the run's phases. That's about 16 TFLOPS, roughly 64% of the RTX 3060's ~25 TFLOPS peak for bf16 matrix math with
fp32 accumulation. Counted the usual way for MFU, as if the full 32,768-row softmax ran throughout, it's about 78%;
Muon's orthogonalization FLOPs aren't counted in either. What made the difference: torch.compile, a batched Muon
(1.7x faster than PyTorch's), the sampled softmax for the first 85% of the run, and batch schedules sized for the GPU.

## Current recipe

- **Model:** 16 layers, 640 dimensions, 10 heads, 84M parameters: RoPE, ReLU² MLPs, RMSNorm, QK-norm, value residual,
  tied embeddings.
- **Tokenizer:** 32k BPE trained on the pretraining mix, one token per digit.
- **Optimizers:** Muon (LR 1e-3, a batched implementation) on the hidden-layer matrices, AdamW (LR 1e-3) on the
  embeddings and norm scales.
- **Schedule:** 200-step warmup, then a linear decay to zero over the last 40% of the time budget; effective batch
  32×512, then 64×512 at 40% and 128×512 at 70%; sampled softmax (targets plus 2,048 random tokens) until 85%, then
  the full softmax.
- **Data:** FineWeb-Edu 30%, ClimbMix 30%, FineMath 25%, python-edu 15%. For the last 20%: 1024-token context, and 35%
  of the mix is task-like text in the chat format (TinyGSM solutions, SQuAD reading, smol-smoltalk chat).
- **Post-training:** one combined SFT at 1024 context (loss on the assistant's replies only), math RL on GSM8K's
  training split (32 problems × 16 samples per step, reward for a correct `#### answer`, the lowest reward for replies
  that never end). Current: SFT, a reading SFT, relabelling with that model's answers, the abstention SFT, 150 steps
  of math RL, then majority-vote SFT followed by 100 steps of math RL.

## Data

| Stage | Data |
|---|---|
| Pretraining | <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">FineWeb-Edu</a>, <a href="https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle">ClimbMix</a> (a shuffled copy of NVIDIA's), <a href="https://huggingface.co/datasets/HuggingFaceTB/finemath">FineMath-4+</a>, <a href="https://huggingface.co/datasets/Avelina/python-edu-cleaned">python-edu</a> (SmolLM's, with file contents) |
| SFT | <a href="https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk">smol-smoltalk</a> (chat), <a href="https://huggingface.co/datasets/TinyGSM/TinyGSM">TinyGSM</a> (GPT-3.5-written Python solutions, decontaminated), SQuAD v1.1 (reading), search demonstrations for TriviaQA and NQ training questions |
| RL | GSM8K's training split |
| Search corpus | The DPR Wikipedia passages (21M, December 2018), indexed with BM25 (tantivy) |
| Evaluation | GSM8K test, SVAMP, TriviaQA and NQ validation, SQuAD validation, HumanEval, MBPP test, HellaSwag, PIQA, ARC |

The first 5,000 documents of each pretraining source are held out for validation, plus a neutral Wikipedia set that no
mix trains on. The project originally used the
<a href="https://huggingface.co/datasets/armanc/scientific_papers">scientific papers</a> dataset (arXiv and PubMed) and
moved to this mix to suit a chat model and RL on math.

## Setup

Requires Python 3.12 or later (runs on 3.14, Ubuntu 26.04) and a CUDA GPU. `torch.compile` also needs the Python
headers and venv support (`sudo apt install python3-dev python3-venv` on Ubuntu). The first compiled run after a fresh
install, or after the compile cache in /tmp is cleared, spends about a minute compiling kernels inside its timed budget
(20% fewer tokens in a 5-minute run), so run something short first before a timed comparison.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd 3060lm

# A speedrun: the 45-minute recipe on the FineWeb-Edu/FineMath speedrun shards
python download_data.py  # speedrun shards, about 3 GB
python prepare_data.py   # trains the original tokenizer, tokenizes every shard on disk
python train.py --name=my-run --compile=true --warmup_steps=200 --warmdown_frac=0.4 --beta2=0.95 \
    --batch_size=16 '--accum_schedule=[[0,2],[0.4,4],[0.7,8]]' --lr=1e-3 --muon_lr=1e-3 --qk_norm=true --activation=relu2 \
    --sampled_k=2048 --sampled_until=0.85 --value_residual=true
```

Any field of `Config` in `train.py` can be set with `--field=value`. Results are appended to `results/pretrain.jsonl`, and logs
and the final model go to `training_runs/<name>/`.

The current model, end to end:

```bash
# Data: pretraining shards, then the post-training and eval sets (about 8.1 GB) and the search index
python download_data.py --all && python download_data.py --model3 && python download_data.py --posttrain
python search.py --build

# Pretraining data: tokenizer v2, then the mix
python prepare_data.py --train_tokenizer=stem32k-v2 --tokenizer_sources=fineweb-edu,finemath,climbmix,python-edu
python prepare_data.py --out=data/tokenized-v2 --tokenizer=tokenizer/stem32k-v2.json \
    --sources=fineweb-edu,finemath,climbmix,python-edu --max_files=fineweb-edu:2,finemath:4
python prepare_data.py --out=data/tokenized-v2 --tokenizer=tokenizer/stem32k-v2.json --neutral
python qa.py --demos && python qa.py --reading   # search and reading demonstrations
python prepare_sft.py --out=midtrain24-src --seq_len=1024 --reading=1 --tinygsm_shards=1 --tinygsm_start=100 \
    --tinygsm_groups=480 --smoltalk_start=5 --smoltalk_groups=150 --gsm8k_repeats=0 --tokenizer=tokenizer/stem32k-v2.json
python prepare_data.py --from_sft=midtrain24-src --name=midtrain24 --tokenizer=tokenizer/stem32k-v2.json --out=data/tokenized-v2
python prepare_sft.py --out=tinygsm1314-src --seq_len=1024 --tinygsm_shards=2 --tinygsm_dir=tinygsm-more --smoltalk_groups=0 \
    --gsm8k_repeats=0 --tokenizer=tokenizer/stem32k-v2.json                     # TinyGSM shards 13-14, in no SFT or RL set
python prepare_data.py --from_sft=tinygsm1314-src --name=tinygsm1314 --tokenizer=tokenizer/stem32k-v2.json --out=data/tokenized-v2

# 24-hour pretraining
python train.py --name=long-640-v4 --compile=true --compile_loss=true --warmup_steps=200 --warmdown_frac=0.2 \
    --beta2=0.95 --lr=1e-3 --muon_lr=1e-3 --normuon_beta2=0.95 --qk_norm=true --activation=relu2 \
    '--accum_schedule=[[0,2],[0.4,4],[0.7,8]]' --sampled_k=2048 --sampled_until=0.85 --free_value_residual=true \
    --num_layers=16 --model_dim=640 --num_heads=10 --time_budget_min=1440 --count_startup=true --batch_size=8 \
    --seq_len=1024 '--seq_schedule=[[0,512],[0.8,1024]]' \
    '--mix={"fineweb-edu":0.3,"climbmix":0.3,"finemath":0.25,"python-edu":0.15,"midtrain24":0,"tinygsm1314":0}' \
    '--mix_schedule=[[0.6,{"fineweb-edu":0.255,"climbmix":0.255,"finemath":0.2125,"python-edu":0.1275,"midtrain24":0,"tinygsm1314":0.15}],[0.8,{"fineweb-edu":0.12,"climbmix":0.12,"finemath":0.1,"python-edu":0.06,"midtrain24":0.35,"tinygsm1314":0.25}]]' \
    --data_dir=../data/tokenized-v2 --tokenizer=tokenizer/stem32k-v2.json --ckpt_every_min=30 --eval_every_min=60

# Post-training (training_runs/post-v4.sh runs the stages after the combined SFT, restarting any that hang)
T=--tokenizer=tokenizer/stem32k-v2.json
python prepare_sft.py --out=sft-v3 --tinygsm_shards=12 --reading=1 --qa=1 --qa_chunks=10 --smoltalk_groups=230 --gsm8k_repeats=0 $T
python sft.py --name=sft-v4 --init=../training_runs/long-640-v4/final.pt --data_dir=../data/sft-v3
python qa.py --demos && python qa.py --reading_more                               # unused search demonstrations
python prepare_sft.py --out=sft-readpilot-v3 --messages=reading-pilot --tinygsm_shards=1 --tinygsm_groups=50 \
    --smoltalk_groups=20 --gsm8k_repeats=0 $T
python sft.py --name=sft-readpilot-v4 --init=../training_runs/sft-v4/final.pt --data_dir=../data/sft-readpilot-v3 \
    --lr=1e-4 --muon_lr=1e-4 --warmup_steps=30 --eval_every=200 --benchmarks=gsm8k,svamp
python qa.py --relabel=../training_runs/sft-readpilot-v4/final.pt --out=relabel-readv4
python prepare_sft.py --out=sft-abstain-read-v4 --qa=1 --qa_demos=relabel-readv4 --tinygsm_shards=1 --tinygsm_groups=100 \
    --gsm8k_repeats=0 --smoltalk_groups=20 $T
python sft.py --name=sft-abstain-read-v4 --init=../training_runs/sft-readpilot-v4/final.pt \
    --data_dir=../data/sft-abstain-read-v4 --lr=1e-4 --muon_lr=1e-4 --warmup_steps=30 --eval_every=200 \
    --benchmarks=gsm8k,svamp,triviaqa,nq
python rl.py --name=rl-abstain-read-v4 --init=../training_runs/sft-abstain-read-v4/final.pt --tasks=math --problems=32 --steps=150
python prepare_sft.py --rl_pool=1                                                  # TinyGSM shard 12 questions
python selfvote.py ../training_runs/rl-abstain-read-v4/final.pt --out=vote-read-r1-v4 --k=8 --problems=16000
python prepare_sft.py --out=sft-vote-read-r1-v4 --messages=vote-read-r1-v4 --qa=1 --qa_demos=relabel-readv4 --qa_chunks=2 \
    --smoltalk_groups=5 --gsm8k_repeats=0 $T
python sft.py --name=sft-vote-read-r1-v4 --init=../training_runs/rl-abstain-read-v4/final.pt \
    --data_dir=../data/sft-vote-read-r1-v4 --lr=5e-5 --muon_lr=5e-5 --warmup_steps=10 --eval_every=50 --benchmarks=gsm8k,svamp
python rl.py --name=rl-vote-read-r1-v4 --init=../training_runs/sft-vote-read-r1-v4/final.pt --tasks=math --problems=32 --steps=100
ln -sfn rl-vote-read-r1-v4 ../training_runs/current                            # training_runs/current: the current model

python posteval.py --val_data=sft-v3 ../training_runs/current/final.pt   # the full results table
python budget.py rl-vote-read-r1-v4                                      # post-training time
python chat.py ../training_runs/current/final.pt                         # chat in the terminal
```

## Project Structure

```
3060lm/
├── download_data.py  - Download the pretraining shards and the post-training and eval data
├── prepare_data.py   - Train tokenizers and tokenize pretraining data (and chat-format data for mid-training)
├── model.py          - Model architecture (attention, plus the shelved recurrent mixers), generation cache
├── train.py          - Pretraining harness, optimizers (batched Muon) and BPB evaluation
├── evaluate.py       - HellaSwag, PIQA and ARC, and BPB on every held-out source
├── downstream.py     - Short SFT, then GSM8K, SVAMP and reading, to judge a pretraining run
├── prepare_sft.py    - Build and pack the SFT data
├── sft.py            - Supervised fine-tuning
├── chat.py           - Chat format, tools, batched cached generation, terminal chat and math evals
├── pytool.py         - Sandboxed Python executor for the Python tool
├── search.py         - BM25 index and search over the Wikipedia passages
├── qa.py             - Search demonstrations, reading data, QA and reading evals, relabelling for abstention
├── rl.py             - RL with verifiable rewards (math, QA, supervised replay)
├── selfvote.py       - Majority-vote distillation data: sampled replies that agree with the majority answer
├── codeeval.py       - HumanEval and MBPP, with the tests run in a separate limited process
├── codegen.py        - Generated programs for code output prediction (RL task, eval, traced SFT demonstrations)
├── posteval.py       - The full post-training table for a checkpoint
├── budget.py         - Post-training time along a checkpoint's lineage
└── targetval.py      - Val BPB on target text (GSM8K and MBPP solutions, docstring functions) beside the general sets
```

`results/` holds the machine-readable record of every run (one JSONL file per kind of run, described in
[results/README.md](results/README.md)); [RESULTS.md](RESULTS.md) is the written account.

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
9. ~~**Shorter post-training**~~: math RL's gain comes in its first 50 steps, so the first RL stage was dropped and
   relabelling uses the SFT model: the same QA with fewer wrong answers (TriviaQA 4.0%, 65% precision), GSM8K 38.9%,
   in 17.5 h.
10. ~~**Majority-vote distillation**~~: SFT on the model's own majority-agreeing replies, then RL, two rounds: GSM8K
    40.7% (1.7 points over the same RL without it), SVAMP 57.2%, TriviaQA 8.1% correct at 68% precision, in 20.2 h.
11. ~~**More reading data**~~: a reading SFT on 115k unused search demonstrations (they beat MRQA's) before the rest of
    post-training: TriviaQA 10.2% correct at 69% precision (score +0.058, from +0.043), math within noise, in 20.7 h.
12. ~~**Last practical ideas**~~: free and dynamic value residual (within noise at 3 hours), mixture-of-experts MLPs
    (37-46% slower here), bidirectional prompt attention in SFT (worse on a causally pretrained base).
13. ~~**Research questions on RL signal**~~ ([RESEARCH.md](RESEARCH.md#rl-with-verifiable-rewards-math-and-code)):
    token-level credit (teacher log-probs, Monte Carlo values, Gemma-2-9B's fixes), DAPO-style batch use, and a
    self-play bug-fixing game. Each signal checks out on its own terms, none moves math beyond rerun noise: at 84M,
    RL's ceiling is set by the model, not by how much the reward says. A larger model told the answer can rework its
    mistakes (9B: 38% of its never-solved problems vs 11% for fresh tries), the loop to revisit at a larger scale.
14. ~~**A fourth base**~~: TinyGSM in pretraining (shards no post-training set uses, from 60% of the run, in a 20%
    warmdown), NorMuon and a free value residual, chosen by 3-hour runs scored after a short SFT. With the third
    model's post-training unchanged: GSM8K 44.1% (from 39.7%), SVAMP 59.0%, TriviaQA score +0.062, in 19.5 h.
    Halving the combined SFT's TinyGSM (6 shards) saves 6.7 h but loses 2.8 GSM8K and 5.1 SVAMP points, so pretraining
    TinyGSM replaces only part of the SFT's; 15 shards (24.3 h, over budget) end level with 12 (GSM8K 43.4%).
    rl-vote-read-r1-v4 is the final model for the time-limited setting; work moves to the research ideas in
    [RESEARCH.md](RESEARCH.md#research-ideas).

## System Specs

CPU: AMD Ryzen 5 3600  
GPU: NVIDIA GeForce RTX 3060 (12 GB)  
RAM: 32 GB (4 x TEAMGROUP-UD4-3200), with 24 GB given to WSL2 (`memory=24GB` in `.wslconfig`; the default is half)  
SSD: SPCC M.2 PCIe SSD (2 TB)
