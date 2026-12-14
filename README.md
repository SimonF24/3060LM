# 3060LM

A small language model trained from scratch on one home desktop GPU (NVIDIA RTX 3060, 12 GB): 24 hours of pretraining,
then at most 24 hours of post-training. The repo holds the whole pipeline in PyTorch: tokenizer, pretraining,
supervised fine-tuning (SFT), reinforcement learning (RL), tool use, evaluation, and a record of the experiments behind
each choice, including the ones that failed.

**The final model has 84M parameters** and solves 44.1% of GSM8K, a benchmark of grade-school math word problems, by
writing Python that a sandboxed tool runs. Before post-training, it matches GPT-2 small on HellaSwag and PIQA and beats
it on ARC-Easy, with a third fewer parameters. For factual questions it searches an offline copy of Wikipedia, and it's
trained to say "I don't know" rather than guess.

**Try it:** the weights are on Hugging Face at
[frasersimon/3060LM-84M](https://huggingface.co/frasersimon/3060LM-84M), with an example script that runs the model's
Python (search needs the Wikipedia index, which the [setup](#setup) below builds).

| | First model | **Final model** |
|---|---:|---:|
| GSM8K (test set, 1,319 problems) | 33.6% | **44.1%** |
| SVAMP (simpler word problems, never trained on) | 51.6% | **59.0%** |
| TriviaQA with search: right / wrong / "I don't know" | 0.0 / 0.8 / 99.2% | **12.5 / 6.3 / 81.2%** |
| Post-training time | 21.0 h | **19.5 h** |

**Highlights**
- **Data timing:** adding Python-solved math problems from 60% of the way through pretraining, with two optimizer and
  architecture changes and a shorter learning-rate decay, gained 4.4 GSM8K points with post-training unchanged.
- **Speed:** a 1.7x faster batched Muon optimizer and a sampled softmax were two of the changes that took a 45-minute
  training run from 1.371 to 1.173 bits per byte (lower is better).
- **Learning to abstain:** labelling training questions with the model's own right and wrong answers cut wrong TriviaQA
  answers from 28% to 8% in the second model, while right ones fell from 13% to 8%.
- **Negative results:** token-level RL credit, self-play, distillation and recurrent architectures were all tested and
  didn't help at this size. [What didn't work](#what-didnt) explains why.

**How it was built:** I wrote the original pipeline by hand; it's kept on the [`simon`](../../tree/simon) branch. Since
then I've directed the experiments, with Claude Code writing most of the code and running them, each measured against
that baseline. [RESULTS.md](RESULTS.md) has the experiment log and [RESEARCH.md](RESEARCH.md) the ideas and plans.

**Contents:** [Examples](#examples) · [Results](#results) · [Limitations](#limitations) ·
[What worked](#what-worked) · [What didn't](#what-didnt) · [Speedruns](#speedruns) · [Final recipe](#final-recipe) ·
[Setup](#setup) · [Project structure](#project-structure)

## Examples

Real replies from the final model, chosen to show successes and typical failures. Search output is shortened.

**Math, right.** *James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters
does he run a week?* (GSM8K test)

````
```python
def solution():
    sprints_per_week = 3 * 3
    meters_per_sprint = 60
    total_meters = sprints_per_week * meters_per_sprint
    result = total_meters
    return result
```
>>> solution()
540
#### 540
````

**Math, wrong.** *One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16
glasses. How much does he need to pay for them?* (GSM8K test, shortened; the answer is 64.) The program runs but
misreads the problem:

````
```python
def solution():
    glass_price = 5
    discount = 0.6
    num_glasses = 16
    total_cost = glass_price * num_glasses
    discounted_cost = total_cost * discount
    final_cost = total_cost - discounted_cost
    result = final_cost
    return result
```
>>> solution()
32
#### 32
````

**Search, right.** *What is the capital city of Australia?* The first passage lists six state capitals before the answer:

```
>>> search("What is the capital city of Australia")
[1] Capital city: of Australia are Adelaide; Brisbane; Hobart; Melbourne; Perth; and Sydney. ... the aforementioned
state capitals plus the federal capital Canberra and Darwin ...
#### Canberra
```

**Search, too cautious.** *What is the chemical symbol for gold?* The answer is in the first passage, but it abstains:

```
>>> search("What is the chemical symbol for gold")
[1] Gold: Gold Gold is a chemical element with symbol Au (from ) and atomic number 79 ...
#### I don't know
```

## The challenge

Both budgets are wall-clock time while a training process runs, so a step slowed by other work on the machine costs its
full time. The post-training budget covers every stage after the pretrained checkpoint (SFT, RL, and the generation used
to build training labels), including each process's startup and the evaluations built into those runs. It leaves out an
evaluation before the first training step, separate evaluation afterwards, idle time between stages, and steps lost to a
crash after the last checkpoint. The budgets cover one model's training, not the experiments that led to it.

The target is a small chat model with a STEM bent, because math and code have answers that can be checked automatically,
which RL needs. Inspiration includes [nanochat](https://github.com/karpathy/nanochat),
[the NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt) and
[OpenAI Parameter Golf](https://github.com/openai/parameter-golf/).

## Results

| | Model 1 | Model 2 | Model 3 | **Model 4 (final)** |
|---|---:|---:|---:|---:|
| Run | rl-curriculum | rl-abstain | rl-vote-read-r1-v3 | rl-vote-read-r1-v4 |
| Parameters, pretraining tokens | 101M, 2.15B | 101M, 2.15B | 84M, 2.94B | 84M, 2.88B |
| GSM8K, with the Python tool | 33.6% | 40.8% | 39.7% | **44.1%** |
| SVAMP | 51.6% | 55.8% | 56.6% | **59.0%** |
| TriviaQA with search: right / wrong | 0.0 / 0.8% | 7.5 / 7.8% | 10.2 / **4.5%** | **12.5** / 6.3% |
| Share of TriviaQA answers that are right | | 49% | **69%** | 66% |
| HumanEval / MBPP (Python coding, first try) | | 0.6 / 2.0% | 5.5 / 4.4% | **6.1 / 5.0%** |
| Post-training time | 21.0 h | 24.0 h | 20.7 h | **19.5 h** |

Standard errors are about 1.4 points on GSM8K and 1.6 on SVAMP.

- **Model 1** went through several SFT stages, then RL. It learned to abstain on almost every factual question.
- **Model 2** added reading practice and abstention training on its own answers.
- **Model 3** got a better base (retrained tokenizer, broader data, more tokens), more reading practice, and an SFT on
  its own majority-vote answers.
- **Model 4** kept Model 3's post-training on a new base that saw math problems during pretraining. GSM8K rose 4.4
  points, about 2.3 standard errors. The cost is slightly worse prediction of general text (1.030 against 1.016 bits per
  byte).

With 16 samples per problem and a majority vote, the final model reaches 49.9% on GSM8K and 62.3% on SVAMP. That's
reported separately because it uses 16 times the compute per question.

**Where the math comes from:** mostly from [TinyGSM](https://arxiv.org/abs/2312.09241), 12M synthetic grade-school
problems with Python solutions written by GPT-3.5. Problems sharing any 10-word sequence with the GSM8K test set or SVAMP
were removed. With only GSM8K's own training solutions and a calculator, the first model scored 1.8%.

### Against published small models

Base models, before any post-training, all scored by this repo's own code on the same four multiple-choice benchmarks
(accuracy normalized by answer length):

| Model | Parameters | Training tokens | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|---:|---:|
| **Model 4 base (long-640-v4), 24 h on one RTX 3060** | **84M** | **2.9B** | 31.4% | 61.9% | 45.4% | 24.2% |
| Model 3 base (long-640) | 84M | 2.9B | 31.4% | 62.1% | 46.2% | 24.5% |
| GPT-2 small | 124M | undisclosed (WebText) | 31.7% | 61.9% | 40.5% | 22.4% |
| Pythia-160M | 162M | 300B | 30.5% | 58.4% | 38.4% | 23.2% |
| SmolLM2-135M | 135M | 2T | 43.8% | 68.8% | 58.2% | 29.2% |
| SmolLM2-360M | 362M | 4T | 56.4% | 72.5% | 67.5% | 37.6% |

Standard errors are about 0.5 points on HellaSwag, 1.1 on PIQA, 1.0 on ARC-Easy and 1.2 on ARC-Challenge. The final base
ties GPT-2 small except on ARC-Easy, where it's ahead, and it's ahead of Pythia-160M on PIQA and ARC-Easy with about 1%
of the training tokens. The education-heavy data probably helps on ARC. SmolLM2, trained on trillions of tokens, is well
ahead of all of them.

### Training time of the final model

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

That's the cost of one model, not of the project. The recorded training and labelling runs total about 450 GPU-hours,
including all four models, the speedruns and the failed experiments, but not separate evaluation.

## Limitations

- **Test scores guided development.** Recipes were compared on GSM8K's test set, SVAMP and TriviaQA's validation set, so
  the final scores are probably somewhat optimistic. No untouched test set was kept.
- **One run per 24-hour model.** The 4.4-point gain comes from one full run of each model. The pretraining changes behind
  it were repeated with two seeds at 3 hours, but the full comparison wasn't.
- **Narrow math.** The model handles grade-school word problems of the kind TinyGSM covers. It wasn't tested on harder
  math, and more than half of GSM8K is still wrong.
- **Weak reading.** It answers only about 19% of TriviaQA questions, often abstaining when the answer is in front of it.
- **Chat is barely evaluated,** only by loss on held-out conversations.
- **Not exactly reproducible.** The commands below rebuild the model, but not bit for bit, since runs stop on wall-clock
  time. The [published weights](https://huggingface.co/frasersimon/3060LM-84M) are the ones scored here, for
  non-commercial use (CC BY-NC 4.0).

## Experiments

### What worked

- **A 45-minute speedrun harness** for pretraining changes, scored in bits per byte on fixed held-out text: from a
  baseline of 1.3709 to 1.1732, through Muon, QK-norm, ReLU², batch-size schedules, sampled softmax for most of the
  run, value residuals and a batched Muon implementation 1.7x faster than PyTorch's (table below).
- **Tools over memorization for math.** Writing Python for a sandboxed interpreter, learned from TinyGSM, took GSM8K
  from about 2% to 35-40% after SFT; RL adds 4-6 points on top.
- **Abstention from the model's own answers.** The model answers 50k training questions with search; the ones it gets
  right keep its answer as the target and the rest get "I don't know". After SFT on these, wrong TriviaQA answers fall
  from 23-28% to 3-4% while correct ones fall by only about half, so the model learned which questions it can answer
  rather than abstaining at random (wrong answers rise to 5-8% after the final math RL).
- **Math in pretraining.** In 3-hour runs, TinyGSM problems from 60% of the run, with a shorter learning-rate decay,
  raised GSM8K after a short SFT from 5.5% to 14.9% (6.1% to 14.6% on a second seed). About half of that lead survived
  full post-training. It replaces only part of the TinyGSM in SFT: halving that cost 2.8 GSM8K points, and adding a
  quarter more gained nothing.
- **A better base for the third model:** a tokenizer retrained with code (14% fewer tokens on Python), ClimbMix and
  Python in the mix, and task-like data in the last 20% of pretraining (mid-training). Math stayed level, factual QA
  improved at every stage, and post-training took 2.6 h less.
- **Short RL, SFT before RL.** Math RL's gain comes in its first 50 steps, and SFT applied after RL undoes most of it
  (GSM8K 41.2% to 35.3% after the abstention SFT, recovered by more RL). Ordering every SFT before an RL stage and
  stopping RL early cut post-training from 21.4 h to 17.5 h with the same results.
- **Majority-vote distillation.** The model samples 8 replies to 16k training questions, and an SFT on replies that
  agree with the majority answer (no gold answers used), followed by RL, beats the same RL without it by 1.7 GSM8K
  points. A second round helped one recipe's SVAMP by 3.6 points but didn't help the one the final
  model uses (tested on the third model).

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
  only layer 0's; unconstraining value residual's two weights per head gains 0.002 BPB at no cost, which is within noise, so
  it went into the final base only as a free change.

### How experiments are judged

- **Equal time, not equal steps:** pretraining comparisons run for the same wall-clock time, so slower ideas pay for
  it (architectures with unoptimized kernels were also compared at equal tokens, to separate speed from quality).
- **Noise first:** seeds move the pretraining score by 0.006 at 45 minutes and 0.003 at 3 hours, so smaller single-run
  gains need a repeat. Benchmarks are reported with standard errors.
- **Downstream checks:** short-run pretraining scores didn't predict benchmark gains, so base-model changes are also
  judged after a short SFT, on GSM8K, SVAMP and SQuAD reading.
- **Budget accounting:** `budget.py` sums the training time along a checkpoint's whole lineage, so a variant started from a
  saved stage can't quietly exceed 24 hours.
  Runs before November 23, 2026 (including sft-v3, the third model's first stage) started the clock at the first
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

The third model's 24-hour run (long-640: 84M parameters, 62.9M of them in the layers' matrices) averaged 34.0k tokens/s. A training
token costs 6 FLOPs per matrix parameter plus attention: about 450 MFLOPs at 512 context with the sampled softmax
(targets plus 2,048 random vocabulary rows) and 629 MFLOPs at 1,024 context with the full softmax, 477 averaged over
the run's phases. That's about 16 TFLOPS, roughly 64% of the RTX 3060's ~25 TFLOPS peak for bf16 matrix math with
fp32 accumulation. Counted the usual way for MFU, as if the full 32,768-row softmax ran throughout, it's about 78%;
Muon's orthogonalization FLOPs aren't counted in either. What made the difference: torch.compile, a batched Muon
(1.7x faster than PyTorch's), the sampled softmax for the first 85% of the run, and batch schedules sized for the GPU.

## Final recipe

- **Model:** 16 layers, 640 dimensions, 10 heads, 84M parameters: RoPE, ReLU² MLPs, RMSNorm, QK-norm, a free value
  residual (each layer mixes in the first layer's attention values with learned weights), tied embeddings.
- **Tokenizer:** 32k BPE trained on the pretraining mix, one token per digit.
- **Optimizers:** Muon (LR 1e-3, a batched implementation, with NorMuon's per-row scaling) on the hidden-layer matrices,
  AdamW (LR 1e-3) on the embeddings and norm scales.
- **Schedule:** 200-step warmup, constant, then a linear decay to zero over the last 20% of the time budget; effective
  batch 32×512, then 64×512 at 40% and 128×512 at 70%; sampled softmax (targets plus 2,048 random tokens) until 85%,
  then the full softmax.
- **Data:** FineWeb-Edu 30%, ClimbMix 30%, FineMath 25%, python-edu 15%. From 60% of the run, TinyGSM is 15% of the mix.
  For the last 20%, the context grows to 1,024 tokens, TinyGSM is 25%, and another 35% is task-like text in the chat
  format (TinyGSM solutions, SQuAD reading, smol-smoltalk chat).
- **Post-training:** a combined SFT, a reading SFT, an abstention SFT on questions labelled with the model's own answers,
  150 steps of math RL, an SFT on majority-vote answers, and 100 more steps of math RL. RL uses GSM8K's training split
  (32 problems × 16 samples per step), rewarding a correct final answer.

## Data

| Stage | Data |
|---|---|
| Pretraining | <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">FineWeb-Edu</a>, <a href="https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle">ClimbMix</a> (a shuffled copy of NVIDIA's), <a href="https://huggingface.co/datasets/HuggingFaceTB/finemath">FineMath-4+</a>, <a href="https://huggingface.co/datasets/Avelina/python-edu-cleaned">python-edu</a> (SmolLM's, with file contents); later in the run, TinyGSM, SQuAD and smol-smoltalk |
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

The final model, end to end (about 44 hours of training after the downloads and data builds):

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

# Post-training (scripts/post_training.sh runs the stages after the combined SFT, restarting any that hang)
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
ln -sfn rl-vote-read-r1-v4 ../training_runs/current                            # training_runs/current: the final model

python posteval.py --val_data=sft-v3 ../training_runs/current/final.pt   # the full results table
python budget.py rl-vote-read-r1-v4                                      # post-training time
python chat.py ../training_runs/current/final.pt                         # chat in the terminal
```

## Project structure

```
3060lm/
├── Pretraining
│   ├── download_data.py  - Download the pretraining shards and the post-training and eval data
│   ├── prepare_data.py   - Train tokenizers and tokenize the pretraining data
│   ├── model.py          - The transformer, the recurrent variants that were tested, and the generation cache
│   └── train.py          - Training loop, optimizers (batched Muon), data mixing and bits-per-byte evaluation
├── Post-training
│   ├── prepare_sft.py    - Build and pack the SFT data
│   ├── sft.py            - Supervised fine-tuning
│   ├── rl.py             - RL with verifiable rewards (GRPO-style)
│   ├── selfvote.py       - SFT data from the model's majority-vote answers
│   ├── qa.py             - Search and reading data, QA evals, and relabelling for abstention
│   └── budget.py         - Post-training time along a checkpoint's lineage
├── Tools and generation
│   ├── chat.py           - Chat format, batched cached generation, terminal chat and math evals
│   ├── pytool.py         - Restricted Python executor
│   └── search.py         - BM25 index and search over 21M Wikipedia passages
├── Evaluation
│   ├── evaluate.py       - HellaSwag, PIQA, ARC, and bits per byte
│   ├── refeval.py        - Published models through the same benchmark code
│   ├── downstream.py     - Judge a pretraining run after a short SFT
│   ├── targetval.py      - Bits per byte on text like what the model must write
│   ├── codeeval.py       - HumanEval and MBPP
│   └── posteval.py       - The full results table for a checkpoint
└── Experiments: *_study.py, detect_*.py, codegen.py and the rest, each described at the top of its file
scripts/post_training.sh  - The post-training stages after the combined SFT, restarted if they hang
hf/                       - Builds the Hugging Face release (transformers model, example, model card) and checks it
results/                  - Machine-readable records, one JSONL file per kind of run
```

[results/README.md](results/README.md) describes the records. Data, tokenizers, checkpoints and logs aren't in the repo:
the commands above create them in `data/`, `tokenizer/` and `training_runs/`.

## What's next

The fixed-budget model is finished. Next are questions that are interesting even if they lose at equal training time,
starting with recurrent depth: whether running a block of layers more times at test time improves math. The plans are in
[RESEARCH.md](RESEARCH.md#research-ideas).

## System Specs

CPU: AMD Ryzen 5 3600  
GPU: NVIDIA GeForce RTX 3060 (12 GB)  
RAM: 32 GB (4 x TEAMGROUP-UD4-3200), with 24 GB given to WSL2 (`memory=24GB` in `.wslconfig`; the default is half)  
SSD: SPCC M.2 PCIe SSD (2 TB)
