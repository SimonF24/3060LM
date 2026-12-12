# Experiment log

The detailed record behind the [README](README.md), which has the summary and the final results. Sections are kept as
they were written, so "the current model" in an older section means the best model at that time. Configs and metrics for
each run are in [`results/`](results/README.md). Scripts named under `training_runs/` were local and aren't in the repo.

**Where to look**
- **The final model:** [its base, post-training and follow-ups](#the-fourth-base-long-640-v4)
- **Earlier models:** [second](#second-model-sft-v2--rl-v2), [third](#third-model-sft-v3--rl-v3--sft-abstain-v3--rl-abstain-v3), [third with reading SFT](#the-current-recipe-with-the-reading-sft-sft-readpilot-v3----rl-vote-read-r2-50-v3)
- **Pretraining:** [speedruns](#speedruns), [learning-rate decay and TinyGSM](#warmdown-test-tinygsm-a-gentler-decay-a-shorter-warmdown-37), [when to start TinyGSM](#when-should-tinygsm-start-full-3-hour-runs-two-seeds-40), [NorMuon and value residual](#normuon-and-free-value-residual-on-the-new-recipe-41)
- **Math:** [TinyGSM pilot](#tinygsm-pilot-sft-tinygsm), [majority vote](#majority-vote-on-math-chatpy---pass_k), [majority-vote distillation](#majority-vote-distillation-selfvotepy--sft-vote50-v3-sft-vote625-v3)
- **Search and abstention:** [first results](#search-and-abstention-results), [reading data](#reading-sft-pilots-our-search-data-vs-mrqa-sft-readpilot-v3-sft-readmrqa-v3), [what search misses](#research-how-much-qa-is-lost-to-search-query_studypy)
- **Negative results:** [distillation](#distillation-chain-18), [token-level credit](#research-can-a-teacher-with-privileged-context-assign-token-level-credit-credit_studypy), [self-play](#planted-bug-game-phase-0-the-detective-detect_gamepy-rlpy---tasksmathdetect), [mixture of experts](#mixture-of-experts-throughput-check), [bidirectional prompts](#bidirectional-prompt-attention-in-sft-sft-bidir-v3)

**Terms:** BPB is bits per byte of held-out text, lower is better. Warmdown is the final learning-rate decay. SFT is
supervised fine-tuning. TinyGSM shards are its 17 data files.

## Speedruns

Each run trains for a fixed **45 minutes** of wall-clock time on the RTX 3060, then reports bits-per-byte
(BPB) on fixed held-out val text: 2M tokens each of FineWeb-Edu and FineMath-4+, at 512 context.
**Score = weighted BPB** (70% FineWeb-Edu / 30% FineMath, the same as the training mix). Lower is better.
Full configs and metrics for every run are in `results/pretrain.jsonl`.

| # | Change | Weighted BPB | FineWeb-Edu | FineMath | Params | Tokens | tok/s |
|---|--------|-------------:|------------:|---------:|-------:|-------:|------:|
| 00 | Baseline: original model and recipe (AdamW 1e-4 constant, bs 16×512) | 1.3709 | 1.3860 | 1.3358 | 57.7M | 86M | 31.9k |
| 01 | `torch.compile` | 1.3274 | 1.3464 | 1.2831 | 57.7M | 113M | 41.9k |
| 02 | LR schedule: 1e-3 peak, 200-step warmup, linear decay over last 40%, β2 = 0.95 | 1.3241 | 1.3351 | 1.2985 | 57.7M | 114M | 42.3k |
| 02b | Same as 02, seed 1338 | 1.3180 | 1.3308 | 1.2880 | 57.7M | 115M | 42.6k |
| 02c | Same as 02, peak LR 5e-4 | 1.3199 | 1.3318 | 1.2922 | 57.7M | 114M | 42.1k |
| 03a | 02c with effective batch 32×512 (grad accumulation) | 1.2809 | 1.2984 | 1.2401 | 57.7M | 116M | 43.1k |
| 03b | 02c with batch 8×512 | 1.4023 | 1.4087 | 1.3873 | 57.7M | 101M | 37.5k |
| 03c | 02c with effective batch 64×512 | 1.2812 | 1.3013 | 1.2344 | 57.7M | 110M | 40.6k |
| 03d | 02c with effective batch 128×512 | 1.3096 | 1.3287 | 1.2652 | 57.7M | 110M | 40.6k |
| 03e | 03c with peak LR 1e-3 | **1.2604** | 1.2816 | 1.2109 | 57.7M | 110M | 40.6k |
| 03f | 03c with peak LR 2e-3 | 1.2622 | 1.2832 | 1.2134 | 57.7M | 109M | 40.4k |
| 04a | 03e + Muon on hidden layers, LR 2e-3 | **1.2358** | 1.2592 | 1.1811 | 57.7M | 102M | 37.6k |
| 04b | 03e + Muon on hidden layers, LR 6e-3 | 1.3776 | 1.3898 | 1.3491 | 57.7M | 101M | 37.4k |
| 04c | 03e + Muon on hidden layers, LR 1e-3 | **1.2308** | 1.2545 | 1.1754 | 57.7M | 102M | 37.6k |
| 04d | 03e + Muon on hidden layers, LR 3e-3 | 1.2491 | 1.2715 | 1.1968 | 57.7M | 102M | 37.9k |
| 04e | 03e + Muon on hidden layers, LR 5e-4 | 1.2393 | 1.2628 | 1.1847 | 57.7M | 104M | 38.6k |
| 05a | 04c + QK-norm | 1.2232 | 1.2489 | 1.1632 | 57.7M | 100M | 37.2k |
| 05b | 04c + zero-init output projections | 1.2294 | 1.2535 | 1.1731 | 57.7M | 104M | 38.5k |
| 05c | 04c + untied embeddings | 1.2464 | 1.2682 | 1.1955 | 74.5M | 103M | 38.0k |
| 04f | 04c, seed 1338 | 1.2301 | 1.2546 | 1.1731 | 57.7M | 104M | 38.6k |
| 05d | 05a (QK-norm), seed 1338 | 1.2201 | 1.2466 | 1.1583 | 57.7M | 102M | 37.7k |
| 06a | 04c + GQA, 2 KV heads | 1.2316 | 1.2550 | 1.1772 | 53.0M | 108M | 40.1k |
| 06b | 04c + GQA, 4 KV heads | 1.2282 | 1.2519 | 1.1728 | 54.5M | 107M | 39.7k |
| 07a | QK-norm + ReLU² | 1.2193 | 1.2448 | 1.1599 | 48.2M | 113M | 42.0k |
| 07b | QK-norm + MLP width 1365 | 1.2215 | 1.2472 | 1.1616 | 54.5M | 103M | 38.2k |
| 07c | QK-norm + factorized embedding and head, 256 dims | 1.2285 | 1.2554 | 1.1655 | 49.6M | 113M | 41.9k |
| 07d | QK-norm + looped: 8 unique layers, 12 effective | 1.2305 | 1.2554 | 1.1723 | 44.0M | 105M | 38.7k |
| 07e | QK-norm + looped: 12 unique layers, 20 effective | 1.2526 | 1.2767 | 1.1965 | 57.7M | 73M | 27.1k |
| 08a | 07a (QK-norm + ReLU²), seed 1338 | 1.2136 | 1.2405 | 1.1506 | 48.2M | 118M | 43.8k |
| 08b | 07a + MLP width 2048 | 1.2156 | 1.2413 | 1.1557 | 54.5M | 109M | 40.3k |
| 08c | 07a + GQA, 4 KV heads | 1.2164 | 1.2418 | 1.1571 | 45.1M | 119M | 44.2k |
| 09a | 07a + logit softcap 15 | 1.2154 | 1.2416 | 1.1543 | 48.2M | 113M | 41.8k |
| 09b | 07a + windows start at document boundaries | 1.3059 | 1.3143 | 1.2863 | 48.2M | 116M | 43.0k |
| 09c | 07a + LR floor at 10% of peak | 1.2148 | 1.2408 | 1.1542 | 48.2M | 118M | 43.8k |
| 09d | 09c + EMA over the last 10%, decay 0.99 | 1.2143 | 1.2402 | 1.1537 | 48.2M | 118M | 43.8k |
| 10a | 07a + softcap, LR floor, EMA | 1.2132 | 1.2392 | 1.1524 | 48.2M | 114M | 42.3k |
| 10b | 10a, seed 1338 | 1.2107 | 1.2378 | 1.1476 | 48.2M | 115M | 42.7k |
| 10c | 07a + sequence length 128, then 256 at 30%, 512 at 60% | 1.2124 | 1.2392 | 1.1499 | 48.2M | 118M | 43.6k |
| 10d | 07a + effective batch 32, then 64 at 40%, 128 at 70% | 1.2086 | 1.2352 | 1.1464 | 48.2M | 117M | 43.4k |
| 10e | 07a + embedding skip connections | 1.2154 | 1.2413 | 1.1549 | 48.2M | 117M | 43.5k |
| 11a | 10d (batch schedule), seed 1338 | 1.2085 | 1.2359 | 1.1445 | 48.2M | 116M | 43.1k |
| 11b | 10d + softcap, LR floor, EMA | 1.2074 | 1.2343 | 1.1447 | 48.2M | 112M | 41.6k |
| 11c | 10d + sequence length schedule | 1.2048 | 1.2321 | 1.1411 | 48.2M | 118M | 43.7k |
| 11d | 07a + Muon momentum 0.97 | 1.2159 | 1.2418 | 1.1557 | 48.2M | 118M | 43.5k |
| 11e | 07a + hashed bigram embedding, 65,536 rows | 1.2216 | 1.2470 | 1.1623 | 81.8M | 112M | 41.5k |
| 12a | 11c (batch and sequence schedules), seed 1338 | 1.2100 | 1.2366 | 1.1481 | 48.2M | 112M | 41.6k |
| 12b | 10d + sampled softmax, 2,048 random tokens, until 70% | 1.1916 | 1.2196 | 1.1262 | 48.2M | 144M | 53.3k |
| 12c | 10d + untie the head at 67% | 1.2144 | 1.2405 | 1.1535 | 48.2M | 111M | 41.2k |
| 12d | 10d + 16k vocabulary | 1.2080 | 1.2393 | 1.1351 | 39.9M | 135M | 49.8k |
| 12e | 07a + effective batch 16, then 32 at 25%, 64 at 50%, 128 at 75% | 1.2169 | 1.2429 | 1.1562 | 48.2M | 107M | 39.7k |
| 13a | 12b (sampled softmax), seed 1338 | 1.1922 | 1.2209 | 1.1253 | 48.2M | 143M | 53.0k |
| 13b | 12b with 512 random tokens | 1.1910 | 1.2193 | 1.1248 | 48.2M | 144M | 53.3k |
| 13c | 12b with 8,192 random tokens | 1.1969 | 1.2245 | 1.1326 | 48.2M | 134M | 49.4k |
| 13d | 12b, sampling until 85% | 1.1882 | 1.2167 | 1.1217 | 48.2M | 153M | 56.8k |
| 13e | 12b + 16k vocabulary | 1.1979 | 1.2295 | 1.1241 | 39.9M | 154M | 57.1k |
| 14a | 13d (sampling until 85%), seed 1338 | 1.1882 | 1.2172 | 1.1206 | 48.2M | 153M | 56.8k |
| 14b | 12b, sampling until 95% | 1.1964 | 1.2248 | 1.1302 | 48.2M | 158M | 58.5k |
| 14c | 12b, sampling throughout | 1.2556 | 1.2853 | 1.1861 | 48.2M | 162M | 59.8k |
| 14d | 13d with 1 random token | 1.1874 | 1.2159 | 1.1210 | 48.2M | 159M | 59.0k |
| 14e | 12b + Muon momentum 0.85 to 0.95 over 300 steps | 1.1901 | 1.2182 | 1.1244 | 48.2M | 148M | 54.9k |
| 15a | 13d + value residual | 1.1770 | 1.2065 | 1.1081 | 48.2M | 151M | 56.0k |
| 15b | 13d, 120 minutes | 1.1202 | 1.1531 | 1.0435 | 48.2M | 410M | 56.9k |
| 15c | 07a, 120 minutes | 1.1417 | 1.1722 | 1.0704 | 48.2M | 312M | 43.3k |
| 16a | 15a (value residual), seed 1338 | 1.1759 | 1.2061 | 1.1053 | 48.2M | 153M | 56.8k |
| 16b | 15a at 16×640, 10-minute probe | 1.4393 | 1.4544 | 1.4040 | 83.9M | 18M | 30.4k |
| 16c | 15a at 16×704, 10-minute probe | 1.5106 | 1.5200 | 1.4886 | 101.0M | 14M | 23.0k |
| 17a | 15a + training mix 80/20, then 55/45 at 60% | 1.1757 | 1.2068 | 1.1031 | 48.2M | 156M | 57.7k |
| 17b | 15a at 16×704, 60 minutes | 1.1861 | 1.2151 | 1.1184 | 101.0M | 94M | 26.0k |
| 17c | 17b with LR 7e-4 | 1.1983 | 1.2269 | 1.1317 | 101.0M | 89M | 24.7k |
| 17d | 17b with LR 1.4e-3 | 1.1904 | 1.2191 | 1.1236 | 101.0M | 89M | 24.6k |
| 19a | 15a with BatchedMuon (same update, same-shape matrices orthogonalized together) | 1.1732 | 1.2031 | 1.1035 | 48.2M | 158M | 58.4k |
| 20a | 19a, training mix ClimbMix 70 / FineMath 30 (score still on FineWeb-Edu / FineMath val) | 1.2140 | 1.2634 | 1.0989 | 48.2M | 166M | 61.4k |
| 20a-seed2 | 20a, seed 1338 | 1.2197 | 1.2690 | 1.1048 | 48.2M | 154M | 56.9k |
| 20b | 19a, training mix FineWeb-Edu 50 / Cosmopedia v2 20 / FineMath 30 | 1.1805 | 1.2139 | 1.1026 | 48.2M | 167M | 61.8k |
| 20c | 19a, training mix FineWeb-Edu 60 / FineMath 25 / python-edu 15 | 1.1828 | 1.2148 | 1.1083 | 48.2M | 166M | 61.5k |
| 21a | 19a with a linear RNN in every layer (`mixer=recurrent`), 158M tokens (67 min) | 1.2022 | 1.2240 | 1.1514 | 51.5M | 158M | 39.3k |
| 21b | 21a with attention kept in layers 5 and 11, 158M tokens (66 min) | 1.1864 | 1.2139 | 1.1221 | 51.0M | 158M | 39.8k |

## Long Run

`long-704`: 16×704 with the 15a recipe at LR 1e-3 for **24 hours**, on the full token set (`data/tokenized-full`, same
val text). It ran with no restarts, and the supervisor and watchdog never triggered.

| Run | Weighted BPB | FineWeb-Edu | FineMath | Params | Tokens | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| long-704 | **0.9838** | 1.0254 | 0.8868 | 101.0M | 2,154M | 24.9k |

Val BPB during the run: 1.3259 at 1h, 1.2041 at 4h, 1.1538 at 9h, 1.0910 at 16h, 1.0571 at 20h, 0.9922 at 21h,
0.9838 at the end. The checkpoints in the middle aren't finished models: the warmdown starts at 60%, and the drop of
0.065 between 20h and 21h comes from switching to the full softmax at 85%. Before that switch the model's predictions
are miscalibrated across the full vocabulary, so the mid-run scores understate it.

`long-640` (the third model's base): 16×640 for **24 hours** with tokenizer v2, mix 23a, and mid-training for the last
20% (1024 context, 35% task-like data from midtrain24: TinyGSM problems 100k-580k of shard 0, all SQuAD reading
demonstrations, smol-smoltalk groups 5-155, 200M tokens, seen about once). No restarts. The 24 hours exclude the hourly
evals and checkpoints, which added 2.3 hours of wall time. BPB is per byte, so it compares across tokenizers:

| Run | Weighted BPB | FineWeb-Edu | FineMath | ClimbMix | python-edu | Wikipedia | Tokens | tok/s | acc_norm mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long-704 | **0.9838** | **1.0254** | **0.8868** | 1.0133 | 1.2420 | **1.2744** | 2,154M | 24.9k | 40.53 |
| long-640 | 1.0161 | 1.0632 | 0.9062 | **0.9887** | **0.7321** | 1.2782 | 2,939M | 34.0k | **41.04** |

acc_norm (hellaswag / piqa / arc-e / arc-c): 31.0 / 61.7 / 45.9 / 23.5 for long-704 and 31.4 / 62.1 / 46.2 / 24.5 for
long-640, within standard errors of 0.5-1.3. The weighted score (FineWeb-Edu 70, FineMath 30) favors long-704, which
trained on that mix; long-640 trades 0.038 on FineWeb-Edu and 0.019 on FineMath for 0.025 on ClimbMix and 0.51 on
Python, with general benchmarks level. Val BPB during the run (weighted): 1.2634 at 1h, 1.1967 at 4h, 1.1441 at 9h,
1.1125 at 16h, 1.0841 at 19.7h (the mid-training switch at 80%), 1.0232 at 21.9h (after the full-softmax switch at
85%), 1.0161 at the end. Whether the trade pays shows after post-training.


## Chat Fine-Tuning (SFT)

`sft-704` fine-tuned long-704 for one epoch on smol-smoltalk plus GSM8K train ×4: 281M tokens, of which 218M are
assistant tokens, packed into 1024-token rows. It ran 4,513 steps of 64 rows at peak LR 3e-4 with linear decay, taking
228.5 min at 21.6k tok/s and 9.4GB peak memory, with no restarts.

| Step | 0 | 1000 | 2000 | 3000 | 4000 | 4513 |
|---|---:|---:|---:|---:|---:|---:|
| Masked val loss | 2.2177 | 1.6033 | 1.5316 | 1.4967 | 1.4797 | 1.4769 |

- **GSM8K test (n=1,319, greedy, strict `#### N`):** 0.0%. No reply used the `####` format, even though about 30k
  GSM8K answers (6% of conversations) were trained on. The model answers math in smol-smoltalk's "To find ..., we
  need to ..." style instead. Taking the last number in the reply as the answer scores 4/300 (1.3%).
- **Samples:** the replies follow the format and stop at the end token, and the code example is correct (a recursive
  factorial). Arithmetic and facts are wrong: "17 * 23 = 23^2", "Pride and Prejudice ... attributed to Jean-Paul Sartre",
  and the sky is blue because of the atmosphere's temperature. Longer replies repeat themselves.

### Math stage with a calculator (`sft-math`)

`sft-math` continued from sft-704 for one epoch on GSM8K train ×3 with its `<<48/2=24>>` annotations kept as calculator
calls (the inserted result isn't trained on), plus 10,000 smol-smoltalk conversations as replay. That's 10.3M tokens in
316 steps of 32 rows at peak LR 1e-4, taking 10 min. Both benchmarks are scored greedily with the calculator available.
SVAMP (all 1,000 problems) is never trained on. "Lenient" takes the last number in the reply.

| Model | Chat val loss | GSM8K strict | GSM8K lenient | GSM8K `####` | SVAMP strict | SVAMP lenient | SVAMP `####` | Calls per reply |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sft-704 | 1.4769 | 0.0% | 2.05% | 0% | 0.0% | 3.4% | 0% | 0 |
| sft-math | 1.4833 | 1.82 ± 0.37% | 2.27% | 64% | 2.9 ± 0.53% | 3.9% | 85% | 4.2 / 3.3 |

- The stage taught the format and the tool: about two-thirds of GSM8K replies and 85% of SVAMP replies end in `#### N`,
  with three to four calculator calls each, and chat val loss barely moves (+0.006).
- Accuracy hardly improves. Lenient scores rise only 0.2 to 0.5 points, within error, so arithmetic wasn't the
  bottleneck: the model sets up the wrong calculations (16*3 for "eats three of 16 eggs", doubling instead of halving).
  Replies without `####` mostly loop until the 320-token limit.
- The strict scores are no longer zero, so RL has some reward signal to start from, but not much.

**pass@k** (sft-math, 16 samples per problem at temperature 1.0, top-k 50, first 200 problems of each, strict scoring):

| Benchmark | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | Problems by correct samples (of 16) |
|---|---:|---:|---:|---:|---:|---|
| GSM8K | 1.1% | 2.2% | 4.3% | 8.4% | 16.0% | 0: 168, 1: 29, 2: 3 |
| SVAMP | 2.6% | 5.0% | 9.6% | 17.8% | 30.5% | 0: 139, 1: 43, 2: 16, 3: 1, 4: 1 |

pass@k grows almost linearly with k, and nearly every solved problem is solved by just one or two samples, so correct
answers are rare draws, not problems the model reliably knows. With groups of 16 samples, an RL step would get reward
signal on 16% of GSM8K problems and 30% of SVAMP problems.

**KV cache:** generation now keeps each layer's keys and values and runs only the newest token per step, as a CUDA
graph (Python couldn't issue the step's small kernels as fast as the GPU ran them). On the real model, cached and
uncached logits match to 3e-5 in fp32. In bf16 both are 0.35 from fp32, so greedy replies can differ at near-ties
(35 of 64 identical); rescored with the cache, sft-math gets GSM8K 1.90% and SVAMP 3.3%, within error of the scores
above. The GSM8K eval went from 18 min to 93 s, and the pass@k run above, which took 89 min, would take about 8.

## RL (`rl-math`)

`rl-math` ran on-policy policy gradient with group baselines (`3060lm/rl.py`) from sft-math: 300 steps of 32 GSM8K
training problems × 16 replies sampled at temperature 1 from the full distribution, with the calculator. Reward is 1
for a correct `#### N` answer. AdamW at 2e-5, 151.6 min, 10.2GB peak, no restarts. GSM8K test and SVAMP are held out.

| Model | GSM8K strict | GSM8K lenient | GSM8K `####` | SVAMP strict | SVAMP lenient | SVAMP `####` | Calls per reply |
|---|---:|---:|---:|---:|---:|---:|---:|
| sft-math (cached rescore) | 1.90% | 2.35% | 63% | 3.3% | 4.3% | 85% | 4.2 / 3.2 |
| rl-math | 3.94 ± 0.54% | 3.94% | 98% | 12.5 ± 1.05% | 12.5% | 99% | 1.7 / 1.8 |

Periodic evals (first 400 problems of each, greedy):

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 2.75% | 3.75% | 3.50% | 3.00% | 3.75% | 4.00% | 6.75% |
| SVAMP | 3.75% | 14.00% | 11.50% | 11.75% | 10.75% | 10.75% | 11.75% |

- SVAMP, which RL never saw, nearly quadruples, and GSM8K doubles. The lenient scores rise just as much, so it isn't only
  the `####` format: replies that used to loop until the token limit now finish, at about 80-100 tokens instead of 170,
  with fewer calculator calls.
- Almost all of the gain arrives in the first 50 steps. After that the training reward stays flat at 1-4% and the
  evals move within noise (the step-300 GSM8K 6.75% on 400 problems is 3.94% on all 1,319). RL fixed how the model
  finishes answers, but with so few correct samples it found little signal to improve the reasoning itself.

## Distillation (chain 18)

Does distilling from a stronger model beat training directly, when the teacher's forward passes count against the
same 45-minute budget? The teachers are SmolLM2-360M and SmolLM2-1.7B. The student is the current speedrun recipe
(12×512) with SmolLM2's 49k tokenizer, which matching the teacher's distribution requires, so it has 56.6M parameters
instead of 48.2M. Distilled runs use loss = 0.5 × KL(teacher ‖ student) + 0.5 × cross-entropy at temperature 1, with
the full softmax (sampled softmax can't produce the student's full distribution) and micro-batch 8 (16 used 13.7GB
with the 1.7B teacher).

| Run | Teacher | Weighted BPB | FineWeb-Edu | FineMath | Tokens | tok/s | Peak memory |
|---|---|---:|---:|---:|---:|---:|---:|
| 16a value residual (our tokenizer) | none | 1.1759 | 1.2061 | 1.1053 | 153M | 56.8k | 6.6GB |
| 18a direct | none | **1.1883** | 1.2082 | 1.1418 | 129M | 47.8k | 9.5GB |
| 18b distilled | SmolLM2-360M | 1.2529 | 1.2645 | 1.2257 | 40M | 14.9k | 10.2GB |
| 18c distilled | SmolLM2-1.7B | 1.4247 | 1.4278 | 1.4172 | 16M | 5.7k | 12.9GB |

Teacher BPB on the same val text (first 150k tokens of each source): SmolLM2-360M 0.8145, SmolLM2-1.7B 0.6743. These
may be flattered, since SmolLM2 trained on FineWeb-Edu and FineMath and may have seen these documents.

- Within the budget, direct training wins clearly. Each teacher forward pass costs more than the student's training
  step, so the 360M teacher cuts the student to 31% of the direct run's tokens and the 1.7B teacher to 12%, and the
  teacher's signal doesn't make up for it. The 1.7B run also peaked at 12.9GB, past the card's 12GB, so it may have
  spilled into system memory and run slower than it otherwise would.
- Per token, the teacher helps a lot, though only later in the run. At about 17M tokens (step 1000 of each, both
  at full LR) the 360M-distilled student's cross-entropy was still worse (4.61 vs 4.24), but by the end of its
  schedule it's well ahead. 18d, 18b's configuration without the teacher with a 15.5-minute budget, reached 1.3444
  (FineWeb-Edu 1.3563, FineMath 1.3167) on 31.8M tokens at 34.2k tok/s. Between 18d and 18a, direct training gains
  about 0.077 BPB per doubling of tokens, which puts it at about 1.32 at 18b's 40.3M tokens, 0.065 behind 18b's
  1.2529. Matching 1.2529 directly would take about 72M tokens, so a 360M-distilled token is worth about 1.8 direct
  tokens, while the teacher cuts throughput 3.2x. Teacher outputs computed elsewhere, or reused across runs, would
  win; computed on this GPU during training, they lose.
- Our 32k tokenizer beats SmolLM2's 49k one at this budget (1.1759 vs 1.1883): the smaller vocab is faster
  (56.8k vs 47.8k tok/s) and puts fewer parameters in the embedding.

## TinyGSM pilot (`sft-tinygsm`)

SFT from sft-704 on TinyGSM's first shard (GPT-3.5-written Python solutions to synthetic grade-school problems) plus
20,000 smol-smoltalk conversations as replay: 691k conversations, 109.6M tokens, 1,692 steps, 86.4 min, same settings
as sft-704. Each solution's docstring (a copy of the question) is removed, the function becomes `solution`, and
`3060lm/pytool.py` runs it for the answer. The reply is the code block, `>>> solution()`, the tool's output (not
trained on) and `#### N`. 3.6% of solutions fail to run or don't return a number and are dropped, and 0.15% of
problems share a 10-word sequence with a GSM8K test or SVAMP problem and are removed. TinyGSM's solutions aren't
verified, so some are wrong.

| Model | Chat val loss | GSM8K | SVAMP (held out) | `####` GSM8K / SVAMP | Tool calls per reply |
|---|---:|---:|---:|---:|---:|
| sft-math | 1.4833 | 1.90% | 3.3% | 63% / 85% | 4.2 calculator |
| rl-math | | 3.94 ± 0.54% | 12.5 ± 1.05% | 98% / 99% | 1.7 calculator |
| sft-tinygsm | 1.5316 | **10.92 ± 0.86%** | **26.6 ± 1.4%** | 93% / 99% | 0.94 / 1.0 Python |

- Scale was what sft-math lacked: with about 100x the problems, GSM8K is 5.7x sft-math's and 2.8x rl-math's, and
  SVAMP, which isn't in TinyGSM's style, is 2.1x rl-math's, without any RL yet.
- Chat val loss rises 0.055, so the 20k replay conversations don't fully protect general chat.
- The run's own SVAMP score (3.9%, in results/sft.jsonl) is wrong: the Python tool capped its worker's memory at
  1GB, but a worker started from a script that imports torch already maps more than that, so calls began failing
  with SystemError partway through the eval. The cap is now the worker's current size plus 1GB, and the scores above
  are a rescore with the fixed tool (in results/benchmarks.jsonl). The training data wasn't affected (96.4% of solutions run
  with the fix vs 96.3%).

### RL from the TinyGSM pilot (`rl-tinygsm`)

`rl.py` from sft-tinygsm with the Python tool: 400 steps of 32 GSM8K training problems × 16 replies, otherwise as
rl-math. 103 min (generation 9-19 s per step with continuous batching), 9.7GB peak, no restarts.

| Model | GSM8K | SVAMP (held out) | Training reward |
|---|---:|---:|---|
| sft-tinygsm (rescored with continuous batching) | 10.54% | 27.2% | |
| rl-tinygsm | **16.60 ± 1.02%** | **29.5 ± 1.4%** | 8% at step 50, 12-25% from step 100 |

Periodic evals (first 400 problems of each, greedy):

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 12.25% | 13.00% | 14.50% | 18.25% | 16.50% | 17.00% | 17.00% | 18.75% | 18.50% |
| SVAMP | 27.25% | 29.25% | 27.50% | 31.00% | 27.50% | 28.25% | 26.00% | 31.00% | 28.75% |

- With about 10% of samples correct, 8-17 of 32 groups per step carry signal (vs 1-5 for rl-math), and RL now
  improves the reasoning rather than just the format: GSM8K rises 6 points, about 5.6 standard errors.
- SVAMP rises 2.3 points, under 2 standard errors. Most of RL's gain stays on the problems it trains on (GSM8K's
  training split, in GSM8K's style).
- Replies stay short (72-87 tokens) with exactly one Python call each.

## TinyGSM, 8 shards (`sft-tinygsm8`)

SFT from sft-704 on TinyGSM shards 0-7 (5.37M problems, docstrings removed, decontaminated) plus 170k smol-smoltalk
conversations as replay (about 12% of tokens): 5.54M conversations, 865.6M tokens, 13,381 steps of 64 rows at the
sft-704 settings, 658.5 min (11.0 h) at 21.9k tok/s, no restarts. Greedy scores with the Python tool:

| Model | TinyGSM problems | Chat val loss | GSM8K | SVAMP (held out) |
|---|---:|---:|---:|---:|
| sft-tinygsm (pilot, 1 shard) | 671k | 1.5316 | 10.54% | 27.2% |
| rl-tinygsm (pilot + RL) | 671k | 1.5958 | 16.60% | 29.5% |
| sft-tinygsm8 | 5.37M | 1.5291 | **30.63 ± 1.27%** | **48.6 ± 1.6%** |

- 8x the problems roughly triples GSM8K (10.5% to 30.6%) and nearly doubles held-out SVAMP (27.2% to 48.6%), so the
  extra data improves math reasoning in general, not only GSM8K's style.
- Chat val loss ends slightly below the pilot's (1.5291 vs 1.5316) despite 8x more math: the larger replay share
  (12% vs 2%) holds general chat steady. It rose to 1.565 by step 2,000, then fell for the rest of the run.

### Math RL from sft-tinygsm8 (`rl-tinygsm8`)

`rl.py` from sft-tinygsm8, as rl-tinygsm (400 steps × 32 GSM8K training problems × 16 replies). 138.4 min (2.3 h),
10.0GB peak, no restarts.

| Model | GSM8K | SVAMP (held out) | Training reward |
|---|---:|---:|---|
| sft-tinygsm8 | 30.63 ± 1.27% | 48.6 ± 1.6% | |
| rl-tinygsm8 | **35.33 ± 1.32%** | 46.9 ± 1.6% | 26% at step 50, 38-43% from step 300 |

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K (first 400) | 33.50% | 35.00% | 34.25% | 36.75% | 39.00% | 37.75% | 39.00% | 38.50% | 36.75% |
| SVAMP (first 400) | 45.25% | 52.25% | 44.25% | 44.25% | 45.75% | 46.50% | 44.50% | 46.75% | 42.75% |

- GSM8K rises 4.7 points (about 2.6 standard errors of the difference), and the training reward climbs from 26% to
  about 40%, with 13-22 of 32 groups carrying signal per step.
- SVAMP doesn't improve (-1.7 points, within error): as with rl-tinygsm, RL on GSM8K's training split sharpens
  GSM8K-style problems rather than math in general.
- Mid-run, replies briefly used 2-3 Python calls each (steps 150-250), then went back to one.

### Cost to general chat

Masked loss on 2,000 held-out smol-smoltalk conversations, and the log-probability benchmarks from `evaluate.py`
(standard errors about 0.45% HellaSwag, 1.1% PIQA, 1.0% ARC-Easy, 1.2% ARC-Challenge):

| Model | Chat val loss | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|---:|
| long-704 (base) | | 28.62% | 62.13% | 51.09% | 21.25% |
| sft-704 | 1.4769 | 29.02% | 61.26% | 47.35% | 22.44% |
| sft-math | 1.4833 | 29.06% | 61.59% | 47.39% | 22.61% |
| rl-math | 1.5492 | 29.12% | 61.32% | 45.58% | 22.95% |
| sft-tinygsm | 1.5316 | 29.02% | 60.72% | 44.74% | 22.18% |
| rl-tinygsm | 1.5958 | 29.08% | 60.17% | 45.20% | 22.53% |

- Chat val loss rises 0.119 from sft-704 to rl-tinygsm (8%): 0.055 from TinyGSM SFT and 0.064 from RL. Each RL run
  adds about 0.065, because RL narrows the model's distribution toward its math replies.
- The benchmarks barely move: HellaSwag and ARC-Challenge are flat, PIQA drops about 1 point (within error) and
  ARC-Easy 2-2.6 points (about 2 standard errors). Chat SFT itself cost more ARC-Easy (51.1% to 47.4%).
- Sampled replies to six general questions (capital of France, study tips, black holes, a poem, viruses vs
  bacteria, reversing a list) read about the same before and after: fluent, with the same kind of factual errors,
  and no Python where it doesn't belong.

## Profile (after the TinyGSM pilot)

Measured on 16×704, micro-batch 16 × 512 for pretraining and 8 × 1024 for SFT:

| Piece | Time |
|---|---:|
| Pretraining micro-batch, full softmax | 345 ms (23.9k tok/s) |
| Pretraining micro-batch, sampled softmax | 269 ms (30.5k tok/s) |
| Body only (no output head) | 255 ms |
| get_batch | 9.7 ms |
| AdamW step | 13.6 ms |
| **Muon step** | **162.5 ms** |
| SFT micro-batch | 357 ms (23.0k tok/s), 80.5% of tokens trained |
| RL decode step, 64 rows | 7.5 ms (256 cache entries) to 10.1 ms (512); 10.2 ms wall |

- Muon is the largest single target. Its cost is per optimizer step, not per token: about 23% of step time at
  accumulation 2, 14% at 4 and 6-8% at 8, or about 15% of a run with the current schedule. PyTorch's version already
  runs Newton-Schulz in bf16 but handles the 96 matrices one at a time, 5 iterations each.
- The full softmax head and loss add 90 ms per micro-batch (26%), and the sampled version 14 ms. The softmax kernels
  run on a materialized fp32 copy of the logits, which a fused loss would avoid.
- RL generation keeps only 33% of its batch busy: replies average 83 tokens, but each 64-row batch runs until its
  longest reply ends. Python overhead per step is small (10.2 ms wall vs 7.5-10.1 ms of GPU replay).
- The GPU wasn't throttling: 1,942 of 2,145 MHz, 128 of 170 W, 72°C.

## Search and abstention (setup)

The search tool is BM25 (tantivy, `3060lm/search.py`) over the DPR Wikipedia passages: the December 2018 English
Wikipedia split into 21,015,324 disjoint 100-word passages (4.7GB download, 13GB index, built in 16 min). Queries
drop common stopwords, which cuts search time from 0.3-0.5 s to about 0.1 s without hurting recall. The tool
returns the top 3 passages.

Answer recall (an accepted answer appears in the top k passages, searching with the question; first 1,000 validation
questions of each):

| | Top-1 | Top-3 | Top-5 | Top-20 |
|---|---:|---:|---:|---:|
| TriviaQA (unfiltered) | 37.4% | 49.7% | 54.8% | 66.1% |
| NQ (open) | 25.0% | 37.7% | 43.9% | 60.4% |

Closed-book baseline: replies to the questions with no search, scored with the RL reward (+1 correct, 0 "I don't
know", -1 wrong; a reply without `####` counts as wrong). "Lenient" counts any accepted answer appearing anywhere in
the reply.

| Model | TriviaQA (first 2,000) score | lenient | NQ (3,610) score | lenient |
|---|---:|---:|---:|---:|
| sft-704 | -1.000 | 7.3% | -1.000 | 2.9% |
| rl-tinygsm | -0.999 | 6.2% | -0.999 | 2.4% |

Neither model ever abstains, and nearly every reply is a confident invention ("Jamie Lee Curtis is a space rock",
"the last time anyone was on the moon was on December 30, 2022").

## Search and abstention (results)

**Search SFT (`sft-search`):** from rl-tinygsm8 on 47.0M tokens: 40k search demonstrations (20k TriviaQA, 20k NQ
training questions), 100k TinyGSM problems and 20k smol-smoltalk conversations as replay. 721 steps at LR 1e-4,
35.6 min. The model searches for 98-99% of questions but abstains 87-88% of the time, about equally whether the
answer is in the retrieved passages (88% of 181 questions) or not (86% of 219): it learned abstention as a default,
not from reading the passages. TriviaQA score -0.089 (2.0% correct, 10.8% wrong), NQ -0.101. GSM8K 31.8%, SVAMP
48.8%, chat val loss 1.524.

**Mixed RL with +1 / 0 / -1 (`rl-mixed`, stopped):** half GSM8K and half TriviaQA/NQ problems per step. The QA
samples went from 45% abstaining to 100% within 19 steps, with correct answers at 0-7%, after which the QA groups
carried no signal. Stopped at step 25 (17 min, development compute).

**Curriculum RL (`rl-curriculum`):** from sft-search, wrong QA answers rewarded 0 for the first 60% of 380 steps,
then -1. Evals score +1 / 0 / -1 throughout. 201.1 min (3.4 h), 14.8GB peak (past the card's 12GB, so it spilled
into system memory).

| Step | Wrong reward | TriviaQA correct | abstain | wrong | score | NQ score | GSM8K | SVAMP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | | 1.2% | 87.0% | 11.8% | -0.105 | -0.092 | 34.00% | 44.00% |
| 100 | 0 | 8.0% | 6.8% | 85.2% | -0.772 | -0.848 | 36.75% | 43.25% |
| 200 | 0 | 8.8% | 1.0% | 90.2% | -0.815 | -0.917 | 35.50% | 46.25% |
| 250 | -1 | 6.2% | 40.8% | 53.0% | -0.468 | -0.507 | 36.00% | 45.50% |
| 300 | -1 | 0.0% | 99.5% | 0.5% | -0.005 | 0.000 | 38.00% | 48.25% |
| 380 (full sets) | -1 | 0.0% | 98.2% | 1.8% | -0.018 | -0.001 | 33.59% | **51.60%** |

(Steps 0-300 are the first 400 questions of each benchmark; the last row is all of them: TriviaQA 11,313, NQ 3,610,
GSM8K 1,319, SVAMP 1,000.)

- The bottleneck is reading, not the reward. Even when wrong answers cost nothing and the model answered nearly
  every question, only about 9% of its answers were right, although about half of TriviaQA questions have an
  accepted answer in the top 3 passages. Under +1 / 0 / -1, answering pays only above 50% confidence, so always
  abstaining is the best policy this model can reach, and RL found it within about 20 steps of the penalty starting.
- What it does achieve is the abstention half of the idea: confident wrong answers fall from about 100% (closed-book)
  to 1.8%. But the model abstains almost regardless of the question, rather than answering the ones it can.
- The math half of the mix kept improving: SVAMP 51.6% is the best so far, GSM8K 33.6%.

## Reading pilot (development compute, toward the second model)

**`sft-reading`:** SFT from sft-704 on 79.1M tokens: all 87,599 SQuAD v1.1 training questions as reading
demonstrations (the question's own paragraph shuffled among 2 BM25 passages from other articles, formatted as search
results; `qa.py --reading`), 40k TriviaQA/NQ search demonstrations and 20k smol-smoltalk conversations. 1,285 steps,
63.9 min.

The go/no-go check (`qa.evaluate_reading`): the reply is started with a search call and results that contain an
answer, and the model writes only the answer. "Precision" is correct / (correct + wrong).

| Model | Passages handed to it | Correct | Abstain | Wrong | Precision |
|---|---|---:|---:|---:|---:|
| sft-search | SQuAD validation paragraph + 2 distractors (2,000) | 1.2% | 88.3% | 10.6% | 10% |
| sft-reading | same | **39.6%** | 4.8% | 55.7% | 42% |
| sft-search | TriviaQA/NQ validation, real BM25 top 3 containing an answer (874) | 2.4% | 88.4% | 9.2% | 21% |
| sft-reading | same | **18.5%** | 63.5% | 18.0% | **51%** |

On the open TriviaQA eval (first 2,000) sft-reading gets 16.0% correct, 63.6% abstain, 20.5% wrong (score -0.045,
precision 44%), against 2.0% / 87.3% / 10.8% for sft-search; NQ 4.4% correct. Some "wrong" answers are near misses
under exact match ("Levi's Stadium in the San Francisco Bay Area" for "Levi's Stadium").

**`rl-reading-test`:** QA-only RL from sft-reading with +1 / 0 / -1 at temperature 1, 80 steps (64.9 min). It
collapsed to abstaining again: 50% abstain at step 1, 86% at step 8, 98% by step 16, 100% from step 32, ending at
99.8% on TriviaQA. Sampled at temperature 1, the model's answers are much worse than its greedy ones (9% correct vs
41% wrong at step 1, about 18% precision, against 44-51% greedy), so RL mostly sees wrong answers.

**`rl-reading-kl`:** the same at temperature 0.6 with a KL penalty toward sft-reading (`kl_beta=0.1`, k3 estimator on
the trained sequences), 50 steps, 27.3 min. Sampled precision started at 25-43%, and abstention rose more slowly,
but in the same direction:

| Step | TriviaQA correct | abstain | wrong | score | precision | NQ score |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 11.2% | 68.2% | 20.5% | -0.092 | 35% | -0.168 |
| 25 | 4.5% | 90.2% | 5.2% | -0.007 | 46% | -0.020 |
| 50 | 3.5% | 92.0% | 4.5% | -0.010 | 44% | -0.007 |

(first 400 questions of each)

- Reading data works: extraction from a handed paragraph goes from 1% to 40%, and greedy precision on real search
  results reaches about 50%. It belongs in the second model.
- QA RL with +1 / 0 / -1 doesn't. The score rises only because answering below 50% precision loses reward on
  average, so RL answers less: wrong answers fall from 20.5% to 4.5%, but two-thirds of the correct answers go too
  (11.2% to 3.5%), and precision barely moves. It shifts the answering threshold rather than improving the model's
  judgment of which questions it can answer, so QA RL is left out of the second model.

## Second model (`sft-v2` → `rl-v2`)

Post-training from long-704 again, with the first model's lessons: one combined SFT instead of separate chat and math
stages, SQuAD reading before search, and more TinyGSM. The SFT data is 8.41M conversations, 1.404B tokens: half of
smol-smoltalk (230 of 460 groups), TinyGSM shards 0-11, all 87,599 SQuAD reading demonstrations and 40k TriviaQA/NQ
search demonstrations. 21,685 steps at the sft-704 settings, 1,027.5 min (17.1 h) at about 22.7k tok/s; then math RL
as rl-tinygsm8 (400 steps × 32 GSM8K problems × 16), 137.1 min (2.3 h). No restarts. The data build ran out of memory
after writing the train set (it kept those arrays while building val); val was copied from sft-tinygsm8, which uses
the same 2,000 conversations, and prepare_sft.py now frees each split first.

| | rl-curriculum (first model) | sft-v2 | rl-v2 |
|---|---:|---:|---:|
| GSM8K | 33.59% | 36.39% | **41.17 ± 1.36%** |
| SVAMP | 51.6% | 52.0% | **57.5 ± 1.56%** |
| Reading, SQuAD paragraph handed (2,000): correct / abstain / wrong | 0.0 / 99.5 / 0.6% | 39.4 / 4.5 / 56.2% | 37.4 / 3.4 / 59.3% |
| Reading, real BM25 top 3 containing an answer (874) | 0.0 / 100 / 0.0% | 16.0 / 67.4 / 16.6% | 17.3 / 59.6 / 23.1% |
| TriviaQA (first 2,000): correct / abstain / wrong | 0.0 / 99.2 / 0.8% | 13.5 / 66.8 / 19.8% | 12.8 / 59.1 / 28.2% |
| TriviaQA score (+1 / 0 / -1) | -0.008 | -0.063 | -0.154 |
| NQ (3,610): correct / abstain / wrong | 0.0 / 99.9 / 0.1% | 3.9 / 79.1 / 17.1% | 4.3 / 69.1 / 26.6% |
| Chat val loss | 1.5871 | 1.6015 | 1.6481 |
| HellaSwag / PIQA / ARC-Easy / ARC-Challenge | 28.79 / 59.85 / 41.04 / 22.70% | 28.81 / 59.25 / 42.47 / 20.73% | 28.68 / 59.36 / 41.84 / 21.16% |
| Post-training time | 21.0 h | 17.1 h | 19.4 h |

Math RL periodic evals (first 400): GSM8K 39.25% at step 0, 40.25-41.75% from step 50; SVAMP 50.50% at step 0,
49.75-55.25% after.

- More TinyGSM (12 shards vs 8) in a single combined SFT, then the same math RL, gives GSM8K +7.6 and SVAMP +5.9
  points over the first model with 1.6 h less post-training. Unlike rl-tinygsm8's, this math RL also lifts SVAMP.
- Reading carries over from the pilot: about 37-39% extraction from a handed paragraph, and 12.8% of TriviaQA answered
  correctly from the model's own searches, against 0% for the first model, which abstains on nearly everything.
- Math RL never sees QA, but it makes the model answer QA more and abstain less: wrong TriviaQA answers rise from
  19.8% to 28.2% and the +1 / 0 / -1 score falls from -0.063 to -0.154.
- Chat val loss is 0.06 above the first model's, with chat a smaller share of the data (about 10% of tokens).
  The log-probability benchmarks are flat between the two models.

### Abstention SFT from rl-v2 (`sft-abstain`)

Targets from the model's own answers (`qa.py --relabel`): rl-v2 answers 25k random TriviaQA and 25k NQ training
questions greedily with search. The ones it gets right keep its reply as the target (11.4% of TriviaQA, 4.8% of NQ),
and the rest get its search call and results followed by `#### I don't know`. In a 500-question pilot per dataset, the
greedy label agreed with the majority of 8 samples at T=0.6 on 97% of questions, so labels come from the greedy reply
only (a ninth of the cost). SFT from rl-v2 on these 50k with the search stage's replay (20k smol-smoltalk, 100k TinyGSM),
lr 1e-4, 801 steps. Time: 0.14 h pilot, 0.71 h for a relabel run that crashed after its first dataset, 1.62 h
relabelling, 0.87 h SFT with evals, 3.3 h in all (rl-v2's lineage is now at 22.7 of 24 h). A bug in the first full run
labelled NQ from one T=0.6 sample instead of the greedy reply; the 491 affected labels (2%) were repaired from the saved
replies before the SFT.

| | rl-v2 | sft-abstain |
|---|---:|---:|
| GSM8K | 41.17% | 35.41% |
| SVAMP | 57.5% | 52.1% |
| TriviaQA (first 2,000): correct / abstain / wrong | 12.8 / 59.1 / 28.2% | 5.6 / 90.4 / 4.0% |
| TriviaQA score (+1 / 0 / -1) | -0.154 | **+0.016** |
| NQ (3,610): correct / abstain / wrong | 4.3 / 69.1 / 26.6% | 0.8 / 96.9 / 2.3% |
| NQ score | -0.223 | -0.015 |
| Chat val loss | 1.6481 | **1.5924** |

- Wrong answers fall 7× on TriviaQA (28.2% → 4.0%) and 12× on NQ, while correct ones fall about 2× and 5×. Abstaining
  at random would cut both by the same factor, so the model learned something about which questions it can answer:
  when it answers TriviaQA it's right 58% of the time, against 31% for rl-v2. That is the first positive TriviaQA score.
- About half of rl-v2's correct TriviaQA answers are lost to abstention, more than the labels ask for (rl-v2 itself
  answered 11.4% of the training questions correctly).
- GSM8K and SVAMP fall about 6 points, back to sft-v2's level: the SFT undoes the math RL's gain.
- Chat val loss improves by 0.056, below sft-v2's, from the smol-smoltalk replay.

### Short math RL from sft-abstain (`rl-abstain`)

rl-v2's math RL settings for 150 steps instead of 400: 56.7 min of training, 1.3 h with the evals. rl-v2's lineage
ends at 24.0 h of post-training, the whole budget.

| | rl-v2 | sft-abstain | rl-abstain |
|---|---:|---:|---:|
| GSM8K | 41.17% | 35.41% | 40.79% |
| SVAMP | 57.5% | 52.1% | 55.8% |
| TriviaQA (first 2,000): correct / abstain / wrong | 12.8 / 59.1 / 28.2% | 5.6 / 90.4 / 4.0% | 7.5 / 84.7 / 7.8% |
| TriviaQA score (+1 / 0 / -1) | -0.154 | +0.016 | -0.003 |
| NQ (3,610): correct / abstain / wrong | 4.3 / 69.1 / 26.6% | 0.8 / 96.9 / 2.3% | 1.7 / 94.0 / 4.3% |
| NQ score | -0.223 | -0.015 | -0.027 |
| Chat val loss | 1.6481 | 1.5924 | 1.6383 |

Periodic evals (first 400): GSM8K 37.00% at step 0, 39.50 / 39.25 / 42.25% at steps 50 / 100 / 150; SVAMP 51.25%,
then 55.00 / 53.50 / 54.75%.

- The math RL recovers nearly all of rl-v2's math (GSM8K within 0.4 points, SVAMP within 1.7) in 150 steps.
- As with rl-v2, math RL makes the model answer QA more: correct TriviaQA answers rise from 5.6% to 7.5% and wrong ones
  from 4.0% to 7.8%, so precision when answering falls from 58% to 49%. The net effect against rl-v2 is still large:
  wrong answers fall from 28.2% to 7.8% for 5.3 points fewer correct ones, and both scores are close to zero instead of
  -0.15 and -0.22.
- Chat val loss keeps some of the SFT's gain (1.638 vs 1.648).

QA scores with a -0.25 penalty for abstaining (answering pays above 37.5% confidence instead of 50%), computed from the
rates above; qa.py's evaluate_qa now reports both as `score` and `score_025`:

| | TriviaQA +1 / 0 / -1 | TriviaQA +1 / -0.25 / -1 | NQ +1 / 0 / -1 | NQ +1 / -0.25 / -1 |
|---|---:|---:|---:|---:|
| rl-curriculum (first model) | -0.008 | -0.256 | -0.001 | -0.251 |
| sft-v2 | -0.063 | -0.230 | -0.132 | -0.330 |
| rl-v2 | -0.154 | -0.302 | -0.223 | -0.396 |
| sft-abstain | **+0.016** | **-0.210** | **-0.015** | **-0.257** |
| rl-abstain | -0.003 | -0.215 | -0.026 | -0.261 |

The ranking hardly changes: abstaining on nearly everything still scores close to the best, because at under 15%
correct no model is right often enough to beat -0.25 by answering more. The penalty matters once reading improves.

## Third model (`sft-v3` → `rl-v3` → `sft-abstain-v3` → `rl-abstain-v3`)

A plain repeat of the second model's post-training on the third model's base (long-640: tokenizer v2, mix 23a, 16×640,
mid-training), for comparison: the same SFT data (re-tokenized; 1.341B tokens instead of 1.404B), the same math RL,
relabelling from the RL model's greedy answers (TriviaQA 13.2% correct, NQ 5.0%), abstention SFT and short math RL,
all at the second model's settings. Every stage keeps its checkpoint. Scores from posteval.py (results/posttrain.jsonl); the
data build ran out of memory while building val again, and val was copied from sft-downstream1024-v2 (the same 2,000
smol-smoltalk test conversations, same tokenizer).

| | sft-v3 | rl-v3 | sft-abstain-v3 | rl-abstain-v3 |
|---|---:|---:|---:|---:|
| GSM8K | 34.65% | 41.17% | 35.33% | 40.41 ± 1.35% |
| SVAMP | 54.0% | 54.4% | 57.0% | 55.1 ± 1.57% |
| Reading, SQuAD paragraph handed (2,000): correct / abstain / wrong | 39.4 / 7.1 / 53.5% | 37.9 / 4.8 / 57.3% | 19.9 / 68.3 / 11.8% | 22.1 / 63.5 / 14.4% |
| Reading, real BM25 top 3 containing an answer (874) | 17.1 / 68.3 / 14.6% | 20.1 / 60.1 / 19.8% | 6.4 / 92.0 / 1.6% | 7.7 / 90.2 / 2.2% |
| TriviaQA (first 2,000): correct / abstain / wrong | 14.6 / 68.1 / 17.3% | 15.1 / 61.8 / 23.2% | 7.2 / 89.5 / 3.3% | 7.5 / 87.6 / 4.9% |
| TriviaQA score (+1 / 0 / -1, and with -0.25 for abstaining) | -0.027, -0.197 | -0.081, -0.235 | **+0.039**, **-0.185** | +0.027, -0.193 |
| NQ (3,610): correct / abstain / wrong | 3.5 / 80.6 / 15.9% | 4.7 / 70.8 / 24.5% | 1.1 / 96.7 / 2.2% | 1.3 / 95.6 / 3.1% |
| NQ score (both) | -0.124, -0.326 | -0.199, -0.376 | -0.011, -0.252 | -0.018, -0.257 |
| Chat val loss (sft-v3's val, per token: not comparable with the second model's) | 1.5796 | 1.6229 | 1.5727 | 1.6121 |
| HellaSwag / PIQA / ARC-Easy / ARC-Challenge (acc_norm) | 30.9 / 58.4 / 39.8 / 22.4 | 31.2 / 59.1 / 39.3 / 22.6 | 31.1 / 58.4 / 39.8 / 23.1 | 31.1 / 58.9 / 40.2 / 23.9 |
| Post-training time, cumulative (budget.py) | 14.0 h | 18.1 h | 20.8 h | **21.4 h** |

Against the second model, stage by stage (second model first):

| | sft | rl | final (rl-abstain) |
|---|---|---|---|
| GSM8K | 36.4 vs 34.7 | 41.2 vs 41.2 | 40.8 vs 40.4 |
| SVAMP | 52.0 vs 54.0 | 57.5 vs 54.4 | 55.8 vs 55.1 |
| Reading, paragraph handed: correct | 39.4 vs 39.4 | 37.4 vs 37.9 | 23.8 vs 22.1 |
| Reading, real BM25 results: correct / wrong | 16.0 / 16.6 vs 17.1 / 14.6 | 17.3 / 23.1 vs 20.1 / 19.8 | 8.7 / 4.1 vs 7.7 / 2.2 |
| TriviaQA: correct / wrong | 13.5 / 19.8 vs 14.6 / 17.3 | 12.8 / 28.2 vs 15.1 / 23.2 | 7.5 / 7.8 vs 7.5 / 4.9 |
| TriviaQA score | -0.063 vs -0.027 | -0.154 vs -0.081 | -0.003 vs **+0.027** |
| acc_norm mean | | | 38.3 vs 38.5 |

- The new base gives the same math (GSM8K within 0.4 points at every stage after RL, SVAMP within error) and the same
  reading after SFT: the SFT includes all of SQuAD reading, so the mid-training reading gain measured after a short
  SFT (32) doesn't survive a full one.
- QA is better at every stage: fewer wrong answers with as many or more correct ones. The final model answers
  TriviaQA with 60% precision against 49%, and its TriviaQA score is the first positive one for a final model.
- 2.6 hours less post-training (21.4 h against 24.0 h), from the faster 16×640: 14.0 h of SFT against 17.1 h.
- rl-v3 took 4.1 h against rl-v2's 2.3 h. From about step 170, the sampled replies (temperature 1) stopped ending: the
  model writes its answer, then repeats `#### 3`-style lines or code until the 320-token limit (6% of samples ended at
  step 180, against 96% at step 160). The reward grades the first answer and doesn't require the reply to end, so
  nothing pushed back, and generation took 2.5 times as long per step. Greedy replies still end (all GSM8K and SVAMP
  replies formatted), the relabelling uses greedy replies, and the abstention SFT restored ending (rl-abstain-v3:
  100% of samples end). rl-v2 never did this.

### Abstention replay inside math RL (`rl-replay-v3`)

One stage in place of rl-v3 → relabelling → sft-abstain-v3 → rl-abstain-v3: math RL from sft-v3 at rl-v3's settings
(400 steps × 32 problems × 16), with each step also training on 64 random rows of sft-abstain-v3's data (the relabel-v3
labels with chat and TinyGSM replay; half an epoch over the run) by masked next-token loss, its gradient clipped
separately and added at weight 1. The labels are rl-v3's, so the relabelling's 2.0 h counts. It's also the first run
with unfinished replies given the lowest reward: 95-99% of sampled replies end throughout, against rl-v3's 0-4%
after step 180.

| | rl-abstain-v3 (four stages) | rl-replay-v3 (one stage) |
|---|---:|---:|
| GSM8K | **40.41 ± 1.35%** | 37.30 ± 1.33% |
| SVAMP | 55.1% | 56.8% |
| Reading, paragraph handed: correct / abstain / wrong | 22.1 / 63.5 / 14.4% | 24.8 / 57.4 / 17.8% |
| Reading, real BM25 results | 7.7 / 90.2 / 2.2% | 5.7 / 92.9 / 1.4% |
| TriviaQA: correct / abstain / wrong | 7.5 / 87.6 / 4.9% | 5.9 / 91.1 / 2.9% |
| TriviaQA score (+1 / 0 / -1, and -0.25 for abstaining) | +0.027, -0.193 | +0.030, -0.198 |
| Precision when answering TriviaQA | 60% | 67% |
| NQ: correct / abstain / wrong | 1.3 / 95.6 / 3.1% | 1.0 / 97.2 / 1.9% |
| Chat val loss | 1.6121 | **1.5807** |
| acc_norm mean | 38.5 | 38.2 |
| Post-training time (budget.py) | 21.4 h | 20.7 h |

Periodic evals (first 400): GSM8K 38.25% at step 0, 37-41% after (41.25% at steps 250 and 350); TriviaQA correct
falls from 8.5% to 2.0% by step 50 and stays at 2-3% (wrong 19.2% → 5-7%).

- The replay does hold abstention through math RL (precision 67% against 60%, fewer wrong answers on both QA sets,
  the same TriviaQA score), and chat val loss is better from the chat replay. But it costs 3.1 points of GSM8K
  (37.3% against 40.4%, about 2.3 standard errors), and math RL from sft-v3 alone reached 41.2%: the supervised
  gradient holds the math back, as the separate abstention SFT did. The first 50 steps also overshoot into
  abstaining (TriviaQA correct 8.5% → 2.0%).
- Not better overall, so rl-abstain-v3 stays the current model. A lower replay weight or fewer rows per step would
  trade some of the abstention back for math.

At replay weight 0.5 (`rl-replay05-v3`; 5.2 h, slowed by other jobs on the CPU, lineage 21.2 h): GSM8K 39.35%, SVAMP
54.2%, TriviaQA 5.95 / 91.1 / 2.95% (score +0.030, the same as weight 1), NQ 1.0 / 96.9 / 2.1%, chat val loss 1.5808,
reading with the paragraph handed 24.9 / 57.2 / 17.9%. Everything but math matches weight 1, and GSM8K's +2.0 points is
within 1.5 standard errors. Measured afterwards on sft-v3: before clipping, the replay gradient's norm is about 0.26
and the RL gradient's about 0.06, so neither is clipped and the replay is 4-5 times the RL gradient at weight 1 and
still twice it at 0.5. Adam normalizes the update's size, so only that ratio matters, and halving it left the replay
in charge. rl.py now logs both norms. Weight 0.2 puts them about level.

At weight 0.2 (`rl-replay02-v3`; 4.5 h, lineage 20.3 h) the replay's gradient norm is 0.22-0.28 before weighting
against the RL's 0.07-0.09, so the weighted replay is 0.6-0.8 times the RL gradient:

| | rl-abstain-v3 (four stages) | replay weight 1 | weight 0.5 | weight 0.2 |
|---|---:|---:|---:|---:|
| GSM8K (± 1.35) | **40.41%** | 37.30% | 39.35% | 39.80% |
| SVAMP | 55.1% | **56.8%** | 54.2% | 55.5% |
| TriviaQA: correct / abstain / wrong | **7.5** / 87.6 / 4.9% | 5.95 / 91.1 / 2.95% | 5.95 / 91.1 / 2.95% | 5.85 / 91.2 / **2.95%** |
| TriviaQA score (0, and -0.25 for abstaining) | +0.027, **-0.193** | +0.030, -0.198 | +0.030, -0.198 | +0.029, -0.199 |
| Precision when answering TriviaQA | 60% | 67% | 67% | 66% |
| NQ: correct / abstain / wrong | 1.3 / 95.6 / 3.1% | 1.0 / 97.2 / 1.9% | 1.0 / 96.9 / 2.1% | 1.0 / 96.9 / 2.1% |
| Reading, paragraph handed: correct | 22.1% | 24.8% | 24.9% | 25.9% |
| Chat val loss | 1.6121 | 1.5807 | 1.5808 | 1.5809 |
| Post-training time | 21.4 h | 20.7 h | 21.2 h | **20.3 h** |

- QA comes out the same at every weight: the abstention labels are learned in the first 50 steps (TriviaQA correct
  8.5% → 2.0-2.2% at every weight) and math RL doesn't move them afterwards. The weight only changes math, and at 0.2
  GSM8K is within half a standard error of rl-abstain-v3.
- Against rl-abstain-v3, weight 0.2 is a trade rather than a win: 2 points fewer wrong TriviaQA answers for 1.65 fewer
  correct ones, the same TriviaQA score (slightly lower with -0.25 for abstaining), better chat loss, better reading
  with the paragraph handed, in one stage and 1.1 h less. rl-abstain-v3 stays the current model; the replay is the
  simpler pipeline at the same quality.
## Code eval (`codeeval.py`)

HumanEval (164) and MBPP's test split (500), pass@1 from greedy replies. HumanEval's prompt goes in a code block
after "Complete the following Python function."; MBPP's task text comes with its three tests, as in the MBPP paper.
The first code block of the reply is run against the tests in its own `python -I` process with memory, CPU-time and
file-size limits and a 10 s timeout. All 664 reference solutions pass the harness and stub solutions fail.

| | HumanEval | MBPP test |
|---|---:|---:|
| rl-abstain (second model; base with almost no code) | 0.6 ± 0.6% | 2.0 ± 0.6% |
| rl-abstain-v3 (third model; 15% python-edu in pretraining) | **4.9 ± 1.7%** | **4.6 ± 0.9%** |

- Code in pretraining shows here, where it didn't on math: with the same post-training data, the third model passes
  8 HumanEval problems against 1, and more than twice as many MBPP problems. Both write a code block in more than 99%
  of replies, so the failures are the code: wrong logic, or on MBPP a function name other than the one the tests call.
- RL signal for code generation: 16 samples at temperature 1 for each of MBPP's 374 training problems pass 1.8% of
  the time; 43 problems (11.5%) pass at least once, and those are the only groups GRPO learns from (GSM8K gives signal
  in about 60% of groups). That's too few problems for code-generation RL on MBPP alone, so code output prediction
  (generated programs, unlimited) or code SFT comes first.

## Code output prediction (`sft-code-v3` → `rl-code-v3`)

The task (codegen.py): a generated program of 5-12 lines (arithmetic, strings, lists, dicts, loops, conditionals) and
"What does this Python program print? Reply with #### followed by the exact output." Reward 1 for the exact printed
line after `####` (whitespace-insensitive), 0 otherwise or if the reply used the Python tool. 200k training programs
and 1,000 held out. rl-abstain-v3 scores 0% (writes `####` in 0.1% of replies), so first a warm start:
`sft-code-v3`, 537 steps from sft-v3 (lr 1e-4) on 45k demonstrations whose replies trace the program's variable changes
in execution order (sys.settrace) and end with `#### output`, mixed with chat and TinyGSM replay. Then `rl-code-v3`:
rl-replay02-v3's one-stage recipe (400 steps, abstention replay at weight 0.2) with a quarter of each step's 32
problems from the code pool. Compared against rl-replay02-v3, the same without code.

| | rl-abstain-v3 (current) | rl-replay02-v3 | sft-code-v3 | **rl-code-v3** |
|---|---:|---:|---:|---:|
| Code output (1,000 held out): correct / formatted | 0.0 / 0.1% | 0.0 / 0.0% | 16.2 / 76.6% | **25.8 / 94.2%** |
| GSM8K | 40.4% | 39.8% | | 40.3% |
| SVAMP | 55.1% | 55.5% | | 52.3% |
| HumanEval / MBPP (pass@1) | 4.9 / 4.6% | 6.1 / 4.4% | | 5.5 / 4.4% |
| Reading, paragraph handed: correct / wrong | 22.1 / 14.4% | 25.9 / 20.7% | | 25.2 / 21.0% |
| TriviaQA: correct / wrong (score) | 7.5 / 4.9% (+0.027) | 5.9 / 3.0% (+0.029) | | 5.8 / 3.3% (+0.025) |
| NQ: correct / wrong (score) | 1.3 / 3.1% | 1.0 / 2.1% | | 0.9 / 2.3% |
| Chat val loss | 1.6121 | 1.5809 | 1.5748 | 1.5772 |
| acc_norm mean | 38.5 | 37.9 | | 37.9 |
| Post-training time (budget.py) | 21.4 h | 20.3 h | | 19.5 h |

Periodic evals (first 400 of each):

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code output | 16.5 | 24.0 | 25.8 | 27.3 | 28.0 | 28.8 | 26.3 | 26.8 | 26.8 |
| SVAMP, rl-code-v3 | 52.3 | 54.3 | 51.8 | 53.3 | 54.3 | 50.8 | 51.0 | 50.3 | 48.3 |
| SVAMP, rl-replay02-v3 | 52.5 | 55.0 | 52.5 | 54.3 | 52.3 | 51.5 | 52.0 | 51.8 | 52.5 |

- The skill is learnable at this size: the traced SFT takes code output from 0% to 16%, and RL adds 10 points, nearly
  all in the first 150 steps (28% by step 200, flat after). With more steps it isn't climbing, so the traces' mistakes
  (loops run the wrong number of times, invented list values) aren't being fixed by outcome reward alone.
- It doesn't transfer: HumanEval and MBPP are level with rl-replay02-v3 (6.1 vs 5.5% is one problem in 164), and
  GSM8K, which runs Python the model writes, is unchanged. Reading code's state isn't what limits writing it here.
- SVAMP is 3.2 points lower (2 standard errors of one model), and in the periodic evals it slides over the second
  half (54 to 48 on the first 400) where rl-replay02-v3 stays flat. GSM8K doesn't move. Likely a small cost of
  sharing the RL steps with code, but one run each can't separate it from noise.
- QA, reading, chat loss and the log-probability benchmarks match rl-replay02-v3.
- Budget: 19.5 h (0.35 h code SFT; RL 3.2 h, faster than rl-replay02-v3's 4.4 h because of less CPU contention and
  shorter code replies). The 37 steps redone after an out-of-memory crash at step 338 (long code sequences in one
  micro-batch; micro-batches are now capped at 4,096 padded tokens) aren't counted, about 15 minutes.
- Not switched to the current model: it adds a narrow skill that nothing else uses and may cost SVAMP.
## Wider RL problem pool (`rl-tinygsm-v3`)

rl-replay02-v3's recipe (from sft-v3, 400 steps, abstention replay at weight 0.2) with half of each step's 32 math
problems from TinyGSM shard 12, which no SFT set uses (`prepare_sft.py --rl_pool=1`): decontaminated like the SFT data,
the answer from running the generated solution, kept if it's a positive whole number and the solution has at least 3
arithmetic steps. 24,462 problems from 150,000 rows (16%); GSM8K's 7,473 then get 0.86 epochs instead of 1.7.

| | rl-replay02-v3 | **rl-tinygsm-v3** |
|---|---:|---:|
| GSM8K | 39.8% | 40.0% |
| SVAMP | 55.5% | 54.5% |
| Reading, paragraph handed: correct / wrong | 25.9 / 20.7% | 26.4 / 20.9% |
| TriviaQA: correct / wrong (score) | 5.9 / 3.0% (+0.029) | 6.0 / 3.4% (+0.026) |
| HumanEval / MBPP | 6.1 / 4.4% | 5.5 / 5.4% |
| Chat val loss | 1.5809 | 1.5810 |
| Post-training time (budget.py) | 20.3 h | 20.3 h |

Periodic evals (first 400 of each):

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K, rl-tinygsm-v3 | 38.3 | 43.0 | 41.3 | 40.3 | 40.3 | 42.3 | 42.0 | 43.5 | 42.8 |
| GSM8K, rl-replay02-v3 | 38.3 | 41.8 | 40.5 | 42.5 | 43.8 | 43.8 | 41.8 | 44.0 | 43.8 |
| SVAMP, rl-tinygsm-v3 | 52.5 | 54.0 | 53.5 | 54.8 | 54.0 | 54.3 | 51.0 | 51.8 | 51.5 |
| SVAMP, rl-replay02-v3 | 52.5 | 55.0 | 52.5 | 54.3 | 52.3 | 51.5 | 52.0 | 51.8 | 52.5 |

- A tie everywhere. The TinyGSM problems give signal (reward +0.43 at step 1 against GSM8K's +0.17, +0.54 by the
  end), but more distinct problems don't move GSM8K or SVAMP.
- SVAMP peaks around step 150 and slips 2-3 points in both runs, so the slip isn't from repeating GSM8K's problems.
  More likely RL itself drifts the model away from what SVAMP rewards (SVAMP's problems are short and one- or two-step;
  the reward here favours long multi-step ones), or it's the noise of 400 questions (standard error 2.5 points).
- The limit on RL at this size isn't the number of problems. Each run's GSM8K gain comes in the first 50 steps
  (38 to 41-43%) and then holds flat, whatever the pool.

## Shorter RL (`rl-short-v3`)

rl-replay02-v3's recipe stopped at 150 steps, with the model also saved at 50 and 100 (`rl.py --save_steps`). The
learning rate is constant after a 10-step warmup and the problem order comes from the same seed, so these are the
first 150 steps of that recipe (step 1 matched exactly; sampling on the GPU isn't bit-identical after that).

| | step 50 | step 100 | step 150 | rl-replay02-v3 (400) |
|---|---:|---:|---:|---:|
| GSM8K | 39.0% | 39.7% | 39.3% | 39.8% |
| SVAMP | **57.9%** | 56.7% | 54.9% | 55.5% |
| Reading, paragraph handed: correct / wrong | 27.2 / 24.7% | 26.0 / 24.0% | 27.1 / 23.9% | 25.9 / 20.7% |
| TriviaQA: correct / wrong (score) | 4.8 / 3.5% (+0.013) | 4.6 / 3.0% (+0.017) | 5.1 / 3.3% (+0.019) | 5.9 / 3.0% (+0.029) |
| NQ score | -0.013 | -0.008 | -0.011 | -0.012 |
| HumanEval / MBPP | 6.1 / 5.0% | 6.7 / 5.6% | 5.5 / 5.4% | 6.1 / 4.4% |
| Chat val loss | 1.5824 | 1.5822 | 1.5828 | 1.5809 |
| RL minutes (with periodic evals) | 33 | 65 | 93 | 261 |
| Post-training time (budget.py) | 16.5 h | 17.1 h | 17.9 h | 20.3 h |

- Math is done by step 50: GSM8K is level with 400 steps at every checkpoint (standard error 1.35), and SVAMP is
  highest at step 50 and falls with more steps (57.9, 56.7, 54.9, then 55.5 at 400; standard error 1.6). The SVAMP
  slide seen in the periodic evals of every run is the same effect on the full set: RL past ~50 steps trades SVAMP
  for nothing on GSM8K.
- What the extra 250 steps buy is QA calibration from the abstention replay: TriviaQA score +0.029 at 400 against
  +0.013-0.019, and 3-4 points fewer wrong reading answers. TriviaQA correct is 0.8-1.3 points lower before 400.
- So about 3 h of the 24 h budget goes to QA calibration that a stronger replay (more rows or weight per step) or
  the separate abstention SFT might buy for less. Freed time can go to SFT, where math gains have come from so far.
- Stronger replay doesn't buy it in 50 steps (`rl-short-r256-v3`: 256 replay rows per step instead of 64, 39 min):
  TriviaQA +0.016 (correct 4.5%, wrong 2.9%), reading correct / wrong 26.9 / 24.5%, NQ -0.011, all level with step 50
  of rl-short-v3 (+0.013, 27.2 / 24.7%), with GSM8K 37.7% and SVAMP 55.4% (within noise of 39.0 / 57.9). Four times the
  supervised abstention examples per step change nothing, so the calibration the 400-step run has comes from the RL
  steps themselves (more reward updates on math), not from how much replay it sees. 16.9 h.

## Majority vote on math (`chat.py --pass_k`)

The current model (rl-abstain-v3; greedy GSM8K 40.4%, SVAMP 55.1%) sampled 16 times per problem on all of GSM8K and
SVAMP. maj@j is the most common `####` answer among j samples, averaged over the 16/j disjoint groups; pass@j is the
chance at least one of j samples is right (the Codex estimator).

| | T | @1 | @2 | @4 | @8 | @16 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K maj | 0.7 | 38.0 | 37.9 | 41.4 | 43.7 | 44.5 |
| GSM8K maj | 1.0 | 35.5 | 35.8 | 40.9 | 45.2 | **46.8** |
| GSM8K pass | 1.0 | 35.5 | 45.1 | 53.7 | 61.6 | 69.1 |
| SVAMP maj | 0.7 | 53.7 | 53.5 | 56.2 | 56.9 | 57.9 |
| SVAMP maj | 1.0 | 51.0 | 51.4 | 55.7 | 58.0 | **58.7** |
| SVAMP pass | 1.0 | 51.0 | 61.0 | 69.1 | 76.0 | 82.4 |

- Voting over 16 samples at T=1.0 gives GSM8K 46.8% and SVAMP 58.7%, +6.4 and +3.6 over greedy; 8 samples get most
  of it (45.2%, 58.0%). A single sample is worse than greedy, and T=1.0 votes better than 0.7 from 8 samples up
  (more varied wrong answers split their votes).
- At least one of 16 samples is right on 69% of GSM8K and 82% of SVAMP, so the model can often solve what it fails
  greedily; RL, which samples 16 replies per problem, hasn't turned that into greedy accuracy (GSM8K rose about 2
  points in RL). A verifier or a vote-trained policy could close more of the 22-point gap.
- Cost at inference: 16 samples of all 1,319 GSM8K problems take about 11 minutes on the 3060. Reported as a separate
  test-time number, not the model's score.

## More SFT in the freed time (`sft-more-v3` → `rl-more-v3`)

Shorter RL frees about 3 h, so this spends 2.5 h of it on more SFT: from sft-v3, one epoch of TinyGSM shards 13-14
(1.34M problems no stage has seen, decontaminated) plus 100k smol-smoltalk conversations sft-v3 didn't use (groups
230-329), 239M tokens, 3,691 steps, lr 1e-4 with 100 warmup steps and linear decay. Then rl-short-v3's 150-step RL,
saved at 50 and 100. Against rl-short-v3 (the same RL from sft-v3). The extra problems are 16% more TinyGSM on top of
sft-v3's 8.4M.

| | sft-v3 | sft-more-v3 | rl-short-v3 @50 / 100 / 150 | rl-more-v3 @50 / 100 / 150 |
|---|---:|---:|---:|---:|
| GSM8K | 34.7% | 35.0% | 39.0 / 39.7 / 39.3 | 37.2 / 37.8 / 39.0 |
| SVAMP | 54.0% | 54.9% | 57.9 / 56.7 / 54.9 | 58.7 / 55.6 / 57.3 |
| Reading, paragraph handed: correct / wrong | | | 27.2 / 24.7 → 27.1 / 23.9 | 26.2 / 23.3 → 26.4 / 22.0 |
| TriviaQA score | | | +0.013 / +0.017 / +0.019 | +0.013 / +0.017 / +0.013 |
| HumanEval / MBPP | | | 6.1 / 5.0 → 5.5 / 5.4 | 6.1 / 5.4 → 7.9 / 4.8 |
| Chat val loss | 1.5796 | 1.5430 | 1.582 | 1.546 |
| Post-training time (budget.py) | 14.0 h | 16.5 h | 16.5 / 17.1 / 17.9 h | 18.9 / 19.4 / 20.0 h |

- No math gain: the extra SFT moves GSM8K 0.3 points before RL and none after (37.2-39.0% against 39.0-39.7%, standard
  error 1.35). The earlier scaling (1 to 8 shards: 10.5% to 30.6%) would predict about +1.5 points for 16% more
  problems, which this test can't resolve. A continued SFT at a fifth of sft-v3's peak learning rate may also use new
  problems less well than the same problems inside the original run.
- Chat val loss improves by 0.036 (1.5796 to 1.5430), from the new smol-smoltalk conversations (the val set is
  smol-smoltalk's test split), and holds through RL. Nothing else changes beyond noise.
- So the freed time isn't worth spending on more of the same math data. The best use found so far is just ending
  earlier: rl-short-v3 at step 50 (16.5 h) matches the current recipe at 20.3 h on math.

## Self-labelled abstention (`relabel-sftv3` → `rl-self-v3`)

Why does rl-abstain-v3 answer more TriviaQA correctly (7.5%) than any one-stage run (4.5-5.9%)? The guess: the replay
labels come from rl-v3's answers, but the replay runs train sft-v3, whose knowledge differs, so labels say "answer"
on questions it doesn't know and "abstain" on some it does, and it learns to abstain more. The test: sft-v3 labels
the same 50k TriviaQA/NQ training questions with its own greedy answers (`qa.py --relabel`, 1.8 h; it answers 12.2% of
TriviaQA and 3.8% of NQ right, against rl-v3's 13.2% and 5.0%), the abstention data is rebuilt with those labels
(otherwise the same mix), and the short RL replays it (100 steps, saved at 50).

| | rl-abstain-v3 | rl-replay02-v3 | rl-short-v3 @50 / 100 (rl-v3's labels) | **rl-self-v3 @50 / 100 (own labels)** |
|---|---:|---:|---:|---:|
| TriviaQA correct / abstain / wrong | 7.5 / 87.6 / 4.9 | 5.9 / 91.2 / 2.9 | 4.8 / 91.8 / 3.5 → 4.6 / 92.5 / 2.9 | 3.8 / 93.2 / 2.9 → 4.8 / 92.2 / 3.1 |
| TriviaQA score | +0.026 | +0.029 | +0.013 → +0.017 | +0.009 → +0.017 |
| NQ correct / wrong | 1.3 / 3.1 | 1.0 / 2.1 | 0.7 / 2.0 → 0.7 / 1.5 | 0.5 / 1.4 → 0.6 / 1.6 |
| Reading, paragraph handed: correct / wrong | 22.1 / 14.4 | 25.9 / 20.6 | 27.2 / 24.7 → 26.0 / 23.9 | 26.6 / 24.1 → 27.2 / 24.9 |
| GSM8K / SVAMP | 40.4 / 55.1 | 39.8 / 55.5 | 39.0 / 57.9 → 39.7 / 56.7 | 38.4 / 58.2 → 38.9 / 55.9 |
| Post-training time | 21.4 h | 20.3 h | 16.5 → 17.1 h | 16.2 → 16.8 h |

- The guess is wrong: the model's own labels give the same QA as rl-v3's (TriviaQA 4.8% correct at 100 steps either
  way, score +0.017 either way). Label fit isn't what holds the one-stage runs back.
- What's left is the separate abstention SFT. It trains on the labels for a full epoch at lr 1e-4; replay trains at
  RL's lr of 2e-5, a fifth of that, and with Adam the replay's weight and row count don't change the step size, which
  is why weight 1, 0.5 and 0.2 and 4x the rows all gave the same QA. Abstaining is learned quickly at the small lr;
  telling which questions to answer apparently needs the larger one. Untested.
- Reading's wrong rate (24-25% against rl-abstain-v3's 14.4%) is the clearest cost of dropping the stage: the
  abstention SFT made the model abstain on reading questions it gets wrong far more than replay does.

## Abstention SFT stage in the short recipe (`sft-abstain-self-v3` → `rl-abstain-self-v3`)

The test of the remaining explanation for rl-abstain-v3's QA lead: the separate abstention SFT moves the model much
further along the labels (lr 1e-4, a full epoch) than replay inside RL can at RL's lr of 2e-5. The current pipeline's
last two stages, started from sft-v3 instead of rl-v3: abstention SFT on sft-v3's own labels (sft-abstain-v3's
settings: lr 1e-4, 30 warmup steps, one epoch, 798 steps, 47 min) then 150 steps of math RL without replay
(rl-abstain-v3's settings), saved at 50 and 100. It drops rl-v3's 400 RL steps and the relabelling of rl-v3.

| | rl-abstain-v3 (current) | rl-short-v3 @50 | sft-abstain-self-v3 | **rl-abstain-self-v3 @50 / 100 / 150** |
|---|---:|---:|---:|---:|
| TriviaQA correct / abstain / wrong | 7.5 / 87.6 / 4.9 | 4.8 / 91.8 / 3.5 | 6.6 / 90.3 / 3.1 | 7.5 / 88.3 / 4.2 · 7.8 / 88.0 / 4.1 · 7.5 / 88.5 / 4.0 |
| TriviaQA score | +0.026 | +0.013 | +0.035 | **+0.034 / +0.037 / +0.036** |
| NQ correct / wrong (score) | 1.3 / 3.1 (-0.018) | 0.7 / 2.0 (-0.013) | 0.8 / 1.7 (-0.009) | 1.2 / 1.8 (-0.006) · 1.2 / 1.9 · 1.1 / 1.9 (-0.008) |
| Reading, paragraph handed: correct / wrong | 22.1 / 14.4 | 27.2 / 24.7 | 20.1 / 10.9 | 22.3 / 14.4 · 23.2 / 15.9 · 23.8 / 15.3 |
| Reading, retrieved: correct / wrong | 7.7 / 2.2 | 4.8 / 1.1 | 6.3 / 1.4 | 7.3 / 1.7 · 7.8 / 1.4 · 7.3 / 1.3 |
| GSM8K | 40.4% | 39.0% | 34.3% | 37.4 / 38.4 / 38.9% |
| SVAMP | 55.1% | 57.9% | 54.8% | 56.3 / 55.9 / 54.3% |
| HumanEval / MBPP | 4.9 / 4.6% | 6.1 / 5.0% | 6.1 / 5.2% | 5.5 / 4.6 · 4.3 / 4.2 · 4.9 / 4.4% |
| Chat val loss | 1.6121 | 1.5824 | 1.5731 | 1.5973 / 1.6025 / 1.6061 |
| Post-training time (budget.py) | 21.4 h | 16.5 h | 16.6 h | 16.9 / 17.2 / 17.5 h |

- Confirmed: the separate stage is what gives the QA. From sft-v3 with sft-v3's own labels it matches rl-abstain-v3
  on TriviaQA correct (7.5-7.8%) with fewer wrong (4.0-4.2 vs 4.9), so a better score (+0.036 vs +0.026), and matches
  its reading (14-16% wrong against 24-25% for replay). rl-v3's 400 RL steps before the stage aren't needed for it.
- Math is 1.5-3 points lower on GSM8K (38.9% at 150 steps against 40.4%, standard error 1.35); SVAMP is level. The
  stage costs math at first (sft-abstain-self-v3: GSM8K 34.3%), and RL wins it back over 150 steps: 37.4, 38.4, 38.9.
- So the full four-stage pipeline's extra 4 h buys about 1.5 GSM8K points; QA, reading and SVAMP are as good or
  better in 17.5 h. It's the best QA of any model so far.

## Majority-vote distillation (`selfvote.py` → `sft-vote50-v3`, `sft-vote625-v3`)

Majority vote over 16 samples lifts GSM8K by about 6 points, and some sample is right on 69% of problems, so the model
can often produce answers it doesn't give greedily. The attempt to make greedy decoding answer like the vote: the
current model (rl-abstain-self-v3) samples 8 replies at T=1.0 to 16,000 training questions (all of GSM8K's training
split and 8,527 from the TinyGSM RL pool), and where the most common answer holds at least half the replies, one reply
that reaches it becomes an SFT target. No gold answers are used to choose; they only measure the labels (48 min).

| Majority share | GSM8K train: kept / majority right | TinyGSM pool: kept / majority right |
|---|---:|---:|
| all questions | 7,473 / 50% | 8,527 / 57% |
| ≥ 4 of 8 | 4,363 / 74% | 5,864 / 75% |
| ≥ 5 of 8 | 3,445 / 82% | 4,950 / 81% |
| ≥ 6 of 8 | 2,728 / 88% | 4,150 / 86% |
| 8 of 8 | 1,222 / 96% | 2,281 / 93% |

Two SFTs from rl-abstain-self-v3 (lr 5e-5, 10 warmup steps, one epoch, about 130 steps, 7 min), each on the kept
replies at one threshold plus 8k relabelled QA examples (relabel-sftv3) and 5k smol-smoltalk conversations as replay:

| | rl-abstain-self-v3 | sft-vote50-v3 (≥ 4 of 8, 10,227) | sft-vote625-v3 (≥ 5 of 8, 8,395) |
|---|---:|---:|---:|
| GSM8K | **38.9%** | 36.4% | 36.3% |
| SVAMP | 54.3% | **57.0%** | 54.9% |
| Replies calling the Python tool (GSM8K) | 100% | 97% | 97% |
| TriviaQA correct / wrong (score) | 7.5 / 4.0% (+0.036) | 8.2 / 3.8% (+0.043) | 8.2 / 3.9% (+0.043) |
| Reading, paragraph handed: correct / wrong | 23.8 / 15.3% | 22.1 / 13.5% | 21.8 / 13.4% |
| HumanEval / MBPP | 4.9 / 4.4% | 4.9 / 4.2% | 4.9 / 3.8% |
| Chat val loss | 1.6061 | 1.5769 | 1.5768 |
| Post-training time (budget.py) | 17.5 h | 18.4 h | 18.4 h |

- It doesn't work as SFT: GSM8K falls 2.5 points (about 2 standard errors) at either threshold, and 3% of GSM8K replies
  now skip the Python tool. SVAMP rises 2.7 points at the looser threshold only, within noise of no change. Cleaner
  labels (82% vs 74% right) made no difference.
- The pattern matches the abstention SFT's: SFT on top of an RL-trained model costs math (sft-abstain-self-v3 fell to
  34.3% before its RL). Replies sampled at T=1.0 also carry more slips than greedy ones, even when the answer is right.
- QA improves slightly (TriviaQA +0.043, the best so far) and chat val loss falls 0.03, from the QA and chat replay.
- Not adopted as a final stage. Next would be RL on the vote instead of SFT (reward for agreeing with the majority on
  questions without gold answers), or the vote SFT followed by the RL steps that restored math after the abstention SFT.

Vote SFT then RL (`rl-vote50-v3`): 100 steps of math RL from sft-vote50-v3 at rl-abstain-self-v3's settings, saved at
50 (13.5 and about 27 min):

| | rl-abstain-self-v3 (150 RL steps) | sft-vote50-v3 | rl-vote50-v3 @50 | rl-vote50-v3 @100 |
|---|---:|---:|---:|---:|
| GSM8K | 38.9% | 36.4% | 39.4% | **40.7%** |
| SVAMP | 54.3% | **57.0%** | 55.1% | 53.6% |
| TriviaQA correct / wrong (score) | 7.5 / 4.0% (+0.036) | 8.2 / 3.8% (+0.043) | 7.1 / 3.5% (+0.035) | 6.7 / 3.2% (+0.035) |
| NQ correct / wrong | 1.1 / 1.9% | 0.9 / 3.0% | 0.8 / 1.2% | 0.7 / 1.2% |
| Reading, paragraph handed: correct / wrong | 23.8 / 15.3% | 22.1 / 13.5% | 20.5 / 11.8% | 19.9 / 10.9% |
| Chat val loss | 1.6061 | 1.5769 | 1.5877 | 1.5923 |
| Post-training time (budget.py) | 17.5 h | 18.4 h | 18.6 h | 18.9 h |

- RL wins back the vote SFT's GSM8K loss and goes past it: 40.7% after 100 steps, 1.8 points over the current model
  (1.3 standard errors), the best greedy GSM8K of the short recipe and level with the four-stage rl-abstain-v3 (40.4%).
  SVAMP's gain from the vote SFT doesn't survive (53.6%, within noise of 54.3%).
- It isn't step-matched: this lineage has 250 RL steps against the current model's 150. Earlier RL plateaued after
  50 steps (rl-abstain-self-v3 itself: 37.4, 38.4, 38.9 at 50, 100, 150), so the extra steps alone likely don't give
  1.8 points, but the control (rl-abstain-self-v3 plus 100 more RL steps) hasn't been run.
- QA keeps its score with fewer answers either way (TriviaQA 6.7% correct, 3.2% wrong), and reading answers less too.

The step-matched control (`rl-more100-v3`): 100 more RL steps from rl-abstain-self-v3 without the vote SFT, so both
lineages have 250 RL steps (run under heavy CPU contention, load 13 on 12 cores, which slows it but not its scores):

| | rl-abstain-self-v3 | control @50 | control @100 | rl-vote50-v3 @50 | rl-vote50-v3 @100 |
|---|---:|---:|---:|---:|---:|
| GSM8K | 38.9% | 38.7% | 39.0% | 39.4% | **40.7%** |
| SVAMP | 54.3% | 56.2% | 50.4% | 55.1% | 53.6% |
| TriviaQA correct / wrong (score) | 7.5 / 4.0% (+0.036) | 7.6 / 4.4% (+0.033) | 7.2 / 4.0% (+0.032) | 7.1 / 3.5% (+0.035) | 6.7 / 3.2% (+0.035) |
| Reading, paragraph handed: correct / wrong | 23.8 / 15.3% | 23.6 / 17.4% | 22.8 / 16.4% | 20.5 / 11.8% | 19.9 / 10.9% |
| Chat val loss | 1.6061 | 1.6162 | 1.6256 | 1.5877 | 1.5923 |
| Post-training time (budget.py) | 17.5 h | 17.9 h | 18.2 h | 18.6 h | 18.9 h |

- More RL alone does nothing for GSM8K (39.0% after 100 more steps) and keeps eroding SVAMP (50.4%, the lowest of the
  short-recipe runs) and chat loss. With the vote SFT first, the same 100 steps reach 40.7% on GSM8K, 53.6% on SVAMP
  and a lower chat loss: +1.7 and +3.2 points over the control on the same questions.
- So the vote data helps once RL follows it: about 1.7 GSM8K points (a little over one standard error of either
  score, so suggestive rather than settled), and it slows the SVAMP slide that extra RL causes.
- The cost is about 1.4 h of budget (sampling 0.8 h, SFT 0.1 h, RL 0.45 h) for a lineage at 18.9 h.

Second round (`vote-r2` → `sft-vote-r2-v3` → `rl-vote-r2-v3`): rl-vote50-v3 (the current model after round 1) votes on
GSM8K's training split again and the next 8,527 TinyGSM pool questions (57 min, slowed by CPU contention), then the
same SFT (10,402 kept at ≥ 4 of 8) and 100 RL steps, saved at 50.

| | rl-vote50-v3 (round 1) | rl-vote-r2-v3 @50 | rl-vote-r2-v3 @100 |
|---|---:|---:|---:|
| Majority right on GSM8K train (all / kept) | 50.5 / 74.2% (round 1's sampler) | 54.0 / 77.6% | |
| GSM8K | 40.7% | 40.7% | 40.8% |
| SVAMP | 53.6% | **57.2%** | 53.7% |
| TriviaQA correct / wrong (score) | 6.7 / 3.2% (+0.035) | **8.1** / 3.9% (**+0.043**) | 7.4 / 3.6% (+0.038) |
| NQ correct / wrong | 0.7 / 1.2% | 1.1 / 1.9% | 0.8 / 1.7% |
| Reading, paragraph handed: correct / wrong | 19.9 / 10.9% | 21.5 / 13.0% | 21.4 / 12.3% |
| HumanEval / MBPP | 4.9 / 4.6% | 5.5 / 3.8% | 7.3 / 4.0% |
| Chat val loss | 1.5923 | 1.5862 | 1.5924 |
| Post-training time (budget.py) | 18.9 h | 20.2 h | 20.5 h |

- GSM8K doesn't compound: 40.7-40.8% after round 2, though the sampler's majorities got better (54.0% right on GSM8K
  train against 50.5%).
- At 50 RL steps, round 2 gives the best SVAMP and TriviaQA of the third model's runs (57.2%, 8.1% correct, +0.043),
  and as in every run, the next 50 RL steps take SVAMP back down (53.7%) without helping GSM8K. RL past 50 steps after
  an SFT keeps costing SVAMP; the 50-step checkpoint is the better stopping point.

## Reading as an RL task (`rl-read1-v3`, `rl-read05-v3`)

Reading limits factual QA: with retrieved passages that contain an answer, the current model answers 8.1% correctly
and abstains on 90%. RL on reading, since SFT after RL costs math: from sft-vote-r2-v3 (the stage before the current
model), math RL with a quarter of each step's 32 problems from a reading task. The reply starts from a search call and
results that hold an accepted answer: 22,167 TriviaQA/NQ training questions whose real BM25 results (from the
relabel-sftv3 searches) contain an answer, and as many SQuAD reading items. Reward 1 for a correct answer, 0 for
abstaining, and -1 or -0.5 for a wrong one. 100 steps, saved at 50 (about 35 min each).

| | rl-vote-r2-50-v3 (current, math only) | wrong -1 @50 / @100 | wrong -0.5 @50 / @100 |
|---|---:|---:|---:|
| Reading, paragraph handed: correct / abstain / wrong | 21.5 / 65.5 / 13.0 | 9.9 / 86.9 / 3.2 · 7.9 / 89.6 / 2.5 | 31.4 / 41.4 / 27.2 · 30.2 / 42.8 / 27.0 |
| Reading, retrieved: correct / abstain / wrong | 8.1 / 90.5 / 1.4 | 5.1 / 94.2 / 0.7 · 6.6 / 91.6 / 1.7 | 17.2 / 73.0 / 9.8 · 18.5 / 70.0 / 11.4 |
| TriviaQA correct / abstain / wrong (score) | 8.1 / 88.0 / 3.9 (+0.043) | 5.1 / 92.8 / 2.1 (+0.030) · 5.8 / 91.2 / 3.0 (+0.027) | 13.7 / 73.0 / 13.2 (+0.004) · 14.8 / 70.5 / 14.7 (+0.002) |
| NQ correct / wrong (score) | 1.1 / 1.9 (-0.008) | 0.7 / 1.4 · 1.2 / 2.7 (-0.015) | 3.4 / 11.3 · 3.9 / 12.1 (-0.082) |
| GSM8K / SVAMP | 40.7 / 57.2 | 41.5 / 55.1 · 39.6 / 58.8 | 39.6 / 52.7 · 41.7 / 57.6 |
| Post-training time (budget.py) | 20.2 h | 20.2 / 20.5 h | 20.2 / 20.5 h |

- The reward for a wrong answer sets where the model draws the line, and little else. At -1 it answers less (SQuAD
  reading 13% of the time, at 76% precision, against 34.5% at 62%); at -0.5 it answers far more (59%, at 54%
  precision), and on TriviaQA it nearly doubles correct answers (14.8%, the most of any model) with almost four times
  the wrong ones, so the +1/-1 score falls to zero. Answering pays when the model's chance of being right beats
  wrong/(1 + wrong), 50% at -1 and 33% at -0.5, and the precisions land near those lines.
- These points sit on one risk-coverage curve: more answers, lower precision, at about the rate the threshold implies.
  No sign that reading itself got better, the same as QA RL earlier (it only moved the answering threshold).
- Math is unaffected (GSM8K 39.6-41.7%, SVAMP 52.7-58.8%, all within noise of each other).
- Not adopted: under the +1 / 0 / -1 score the current model stays best. If precision mattered less (a -0.5 penalty
  for wrong answers, or a score of correct alone), rl-read05-v3 would win on factual QA. A skill gain needs a
  different signal than outcome reward on whether to answer: more reading data in SFT (before RL), or a
  confidence threshold chosen at inference (Measurement item 1).

## Cross-layer value residual speedruns (33)

Value residual was one of the largest speedrun gains (15a/16a), and in the trained 24-hour base the last four layers
take 70-84% of their attention values from layer 0, so two richer versions, at 19a's 45-minute recipe (12×512, v1
tokenizer, FineWeb-Edu 0.7 / FineMath 0.3), against same-night reruns of 19a (its original scored 1.1732), two seeds
each, run alternately on a nearly idle CPU:

| Run | Value path | Weighted BPB | FineWeb-Edu | FineMath | Tokens | tok/s |
|---|---|---:|---:|---:|---:|---:|
| 33a / 33d | value residual (19a): own and layer 0's, λ and 1-λ, one λ per layer | 1.1701 / 1.1700 | 1.2002 / 1.2005 | 1.1000 / 1.0988 | 164-166M | 60.8-61.6k |
| 33b / 33c | dense: own and every earlier layer's, learned per head | 1.1862 / 1.1866 | 1.2151 / 1.2160 | 1.1187 / 1.1178 | 131M | 48.3-48.8k |
| 33e / 33f | free: own and layer 0's, two unconstrained weights per head | 1.1680 / 1.1682 | 1.1981 / 1.1987 | 1.0977 / 1.0970 | 163-166M | 60.2-61.3k |
| 33g / 33h | dynamic: free, plus per-position terms on both weights from the layer's normed input (a zero-initialized linear map) | **1.1680 / 1.1653** | 1.1983 / 1.1962 | 1.0973 / 1.0933 | 158-162M | 58.7-60.1k |

- **Dense loses (+0.016):** stacking and mixing every earlier layer's values costs 20% of throughput, hence 20% fewer
  tokens. And it isn't using the extra paths: the learned weights on layers 1 to i-1 stay near zero (-0.11 to +0.0),
  while the weight on layer 0 grows past 1 with depth (0.5 at layer 1, 1.9 at layers 10-11) next to an own weight of
  0.35-0.84. Only layer 0 matters, and value residual's λ + (1-λ) = 1 forbids what the model wants there.
- **Free gains 0.0020 on both seeds** (1.1680 / 1.1682 against 1.1701 / 1.1700) at the same speed, by dropping that
  constraint and giving each head its own pair. The two seeds of each recipe agree to 0.0002 here, so the gain is
  consistent, but it's a fifth of the usual 0.01 margin. The learned weights: layer 0's weight 0.1-0.9 in the first
  layers and 1.2-2.9 in the last four, own 0.4-1.4.
- **Dynamic gains a little more:** 1.1667 on average, 0.0014 under free and 0.0034 under value residual, for 2.5% of
  throughput (11 linear maps from the model width to 16 numbers). Its seeds differ by 0.0027, so the seed-agreement of
  the other pairs was luck and the margins here are within noise of each other; only "free and dynamic both beat
  value residual, by 0.002-0.003" holds up across all four runs.
- Neither clears the 0.01 margin. Free value residual is the zero-cost change and the one to carry into the next base
  (or a 3-hour check); dynamic may add a little on top.
- **3-hour check (34a):** free value residual on the 16×640 3-hour recipe, seed 1337, scores 1.1027 against 1.1041 for
  the same recipe and seed (28b) and 1.1007 at seed 1338 (30d): 0.0014 better than its paired run, 0.0003 worse than
  the two runs' average, with 1-7% fewer tokens (33.9k tok/s on a busier machine, against 34.5k and 36.3k). The
  45-minute gain doesn't show at 3 hours beyond seed noise (0.0034 here), so it's not worth a change to the recipe. On this evidence MUDD's full version would pay the dense
  version's cost for paths the model doesn't use.

## Reading SFT pilots: our search data vs MRQA (`sft-readpilot-v3`, `sft-readmrqa-v3`)

Reading RL only moved the answering threshold, so more reading data in SFT, before any RL. Two pilots from sft-v3 with
the same replay (TinyGSM 50k, 20k smol-smoltalk) and settings (lr 1e-4, 30 warmup steps, one epoch), against sft-v3:

- **Ours (`sft-readpilot-v3`, 1,424 steps, 58 min):** the 115,416 search demonstrations from `qa.py --demos` that no
  SFT had used (TriviaQA/NQ training questions after the first 20k of each): 59,907 answering from real BM25 results
  that contain an accepted answer (copied as written there), 55,509 abstaining where none appears. Labels by string
  match.
- **MRQA (`sft-readmrqa-v3`, 1,003 steps, 43 min; `mrqa_reading.py`):** 115,000 from MRQA's NewsQA, TriviaQA-web,
  SearchQA, HotpotQA and NQ training sets (SQuAD left out, all of it is in SFT), 12k answering and 11k abstaining per
  set: the passage holding an annotated answer among two from its context, or three passages without one;
  decontaminated against the TriviaQA/NQ evals (847 dropped).

| | sft-v3 | sft-readpilot-v3 (ours) | sft-readmrqa-v3 (MRQA) |
|---|---:|---:|---:|
| Reading, retrieved: correct / abstain / wrong | 17.1 / 68.3 / 14.6 | **22.5** / 63.7 / 13.7 | 16.5 / 72.4 / **11.1** |
| Precision, retrieved | 54% | **62%** | 60% |
| TriviaQA: correct / abstain / wrong (score) | 14.6 / 68.1 / 17.3 (-0.027) | **17.2** / 67.3 / 15.4 (**+0.018**) | 13.4 / 74.8 / **11.9** (+0.015) |
| NQ: correct / wrong (score) | 3.5 / 15.9 (-0.124) | **5.8** / 14.2 (**-0.084**) | 3.8 / 12.9 (-0.091) |
| Reading, paragraph handed: correct / abstain / wrong | 39.4 / 7.1 / 53.5 | 22.4 / 52.3 / 25.2 | 20.5 / 61.3 / 18.1 |
| GSM8K / SVAMP | 34.6 / 54.0 | 31.1 / 53.7 | 33.0 / 53.5 |
| Chat val loss | 1.5796 | 1.5783 | 1.5727 |

- Both make reading better rather than only more frequent: on real search results each is more precise than sft-v3
  (62% and 60% against 54%), and ours is right more often and wrong less often at once (22.5 / 13.7 against
  17.1 / 14.6), which RL never managed. The open evals agree: TriviaQA +2.6 correct and -1.9 wrong, NQ +2.3 / -1.7.
- Ours wins on what's correct (TriviaQA 17.2% against 13.4%, NQ 5.8% against 3.8%) at about the same precision; MRQA
  abstains more. Its data is cleaner, but ours matches the evals' own setting: the same Wikipedia passages, the same
  BM25 search, the same kind of questions. MRQA's web and news passages and multi-hop questions are further from it.
- Both cost the handed-paragraph SQuAD check (more abstaining, from the abstaining demonstrations) and 1.6-3.5 GSM8K
  points (less math replay than sft-v3), which RL has recovered in every chain so far.
- Next: the full chain with ours after sft-v3 (relabel with it, abstention SFT, 150 RL steps, two vote rounds).

## The current recipe with the reading SFT (`sft-readpilot-v3` → … → `rl-vote-read-r2-50-v3`)

sft-v3, then the reading SFT (sft-readpilot-v3), then the current recipe from it: relabelling with its own answers
(relabel-readv3, 2.5 h: slowed by another session's 8 CPU runs), the abstention SFT, 150 RL steps
(rl-abstain-read-v3), and the two vote rounds (rl-vote-read-r1-v3 at 100 RL steps, rl-vote-read-r2-50-v3 at 50).

| | rl-abstain-self-v3 | rl-vote-r2-50-v3 (current) | rl-abstain-read-v3 | rl-vote-read-r1-v3 | rl-vote-read-r2-50-v3 |
|---|---:|---:|---:|---:|---:|
| GSM8K | 38.9% | **40.7%** | 38.4% | 39.7% | 40.3% |
| SVAMP | 54.3% | 57.2% | **57.7%** | 56.6% | 53.9% |
| TriviaQA: correct / abstain / wrong | 7.5 / 88.5 / 4.0 | 8.1 / 88.0 / 3.9 | **10.9** / 83.8 / 5.2 | 10.2 / 85.2 / 4.5 | 10.2 / 85.5 / 4.3 |
| TriviaQA score (precision) | +0.036 (65%) | +0.043 (68%) | +0.057 (68%) | +0.058 (69%) | **+0.059 (70%)** |
| NQ: correct / wrong (score) | 1.1 / 1.9 (-0.008) | 1.1 / 1.9 (-0.008) | 2.1 / 2.7 (-0.007) | 1.8 / 2.1 (-0.003) | 1.8 / 2.1 (-0.003) |
| Reading, retrieved: correct / wrong | 7.3 / 1.3 | 8.1 / 1.4 | **11.9** / 2.1 | 10.5 / 2.4 | 10.4 / 2.4 |
| Reading, paragraph handed: correct / abstain / wrong | 23.8 / 60.9 / 15.3 | 21.5 / 65.5 / 13.0 | 12.0 / 81.8 / 6.2 | 11.6 / 82.8 / 5.7 | 10.6 / 83.9 / 5.5 |
| HumanEval / MBPP | 4.9 / 4.4 | 5.5 / 3.8 | 4.3 / 4.4 | 5.5 / 4.4 | 6.1 / 4.4 |
| Chat val loss | 1.6061 | 1.5862 | 1.6095 | 1.5958 | 1.5894 |
| Post-training time (budget.py) | 17.5 h | 20.2 h | 19.5 h | 20.7 h | 21.6 h |

- The reading gain survives the whole chain on the open-QA evals: TriviaQA 10.2-10.9% correct against 7.5-8.1% at the
  same or better precision, the best TriviaQA scores so far (+0.057 to +0.059 against +0.043), NQ the least negative,
  and retrieved reading 10.4-11.9% correct against 7.3-8.1%.
- The SQuAD check with the paragraph handed goes the other way: the model abstains on 82-84% of it (against 61-66%),
  so it gets half as many right (10.6-12.0% against 21.5-23.8%) and fewer wrong; its precision rises a little
  (66% against 62%). The reading data's abstaining examples (real searches without the answer) teach more caution, and
  SQuAD's own-paragraph setup, the one check not like the open evals, pays for it.
- Math follows the earlier pattern: the vote rounds add GSM8K (38.4, 39.7, 40.3%) and cost SVAMP at the end (57.7,
  56.6, 53.9%). Against the current model, the final checkpoint is level on GSM8K (40.3 vs 40.7) and 3.3 points lower
  on SVAMP (about two standard errors); after one vote round it's 1.0 and 0.6 lower, within noise.
- rl-vote-read-r1-v3 (20.7 h) is the balanced candidate: within noise of the current model on math, +2.1 TriviaQA
  correct, score +0.058 against +0.043, NQ and retrieved reading better, the handed-paragraph check worse.

## Mixture-of-experts throughput check

`moe_experts` / `moe_top_k` (model.py) replace each MLP with top-k routed ReLU² experts whose hidden size makes a
token's active compute equal to the dense MLP's, both expert matmuls as one `torch._grouped_mm` each (checked against
a per-token loop to bf16 precision). The backlog's first step: throughput only, 5-minute runs of 19a's 12×512 recipe,
stopping if MoE loses more than about 15%.

| MLP | Parameters | tok/s | Peak memory |
|---|---:|---:|---:|
| dense (hidden 1,536) | 48.2M | 58.0k | 6.6 GB |
| 8 experts, top 2 (hidden 384 each) | 67.2M | 32.2k (-44%) | 7.1 GB |
| 4 experts, top 1 (hidden 384 each, the dense model's parameters) | 48.3M | 36.8k (-37%) | 6.5 GB |
| 16 experts, top 2 (hidden 192 each) | 67.2M | 31.4k (-46%) | 7.0 GB |

- MoE runs at 54-63% of the dense model's speed, far past the 15% line, so it stops here. Even 4 experts at top 1,
  with exactly the dense model's parameters, loses 37%: the cost is routing (softmax, top-k, a sort, gathering and
  scattering every token) and expert matmuls too small to use the tensor cores well, not the extra parameters.
- The comparison flatters MoE slightly: expert weights are 3-D, so AdamW trains them instead of Muon (Muon's cost
  moves off the MLPs), and there's no load-balancing loss. The machine had other CPU jobs (load about 7) throughout.
- At this scale and on this GPU, a 40% throughput loss would have to be bought back by quality per token, and
  published MoE gains at small scale (1.5-2x compute efficiency at best) don't reach that once the routing overhead
  is this large. Closed.

## Bidirectional prompt attention in SFT (`sft-bidir-v3`)

Prefix-LM attention (`sft.py --bidirectional_prompt`): tokens the model doesn't write, the prompt and each tool output,
attend in both directions within their span, so passages are read with their own later words in view; everything the
model writes stays causal. Generation re-reads each span whole (uncached). The reading pilot again (sft-readpilot-v3's
data and settings, from sft-v3) with only the attention changed.

| | sft-v3 | sft-readpilot-v3 (causal) | sft-bidir-v3 (prefix-LM) |
|---|---:|---:|---:|
| Reading, retrieved: correct / abstain / wrong | 17.1 / 68.3 / 14.6 | **22.5** / 63.7 / **13.7** | 19.3 / 66.4 / 14.3 |
| TriviaQA: correct / abstain / wrong (score) | 14.6 / 68.1 / 17.3 (-0.027) | **17.2** / 67.3 / 15.4 (+0.018) | 16.0 / 70.0 / **14.1** (+0.019) |
| NQ: correct / wrong (score) | 3.5 / 15.9 (-0.124) | **5.8** / 14.2 (**-0.084**) | 4.5 / 14.5 (-0.099) |
| Reading, paragraph handed: correct / abstain / wrong | 39.4 / 7.1 / 53.5 | 22.4 / 52.3 / 25.2 | 18.3 / 61.0 / 20.8 |
| GSM8K / SVAMP | 34.6 / 54.0 | 31.1 / 53.7 | 28.1 / 49.5 |
| HumanEval / MBPP | | 7.3 / 4.8 | 3.7 / 3.8 |
| Chat val loss (sft-v3's val) | 1.5796 | **1.5783** | 1.5915 |
| SFT minutes | | 58 | 74 |

- Worse almost everywhere: retrieved reading 3.2 points fewer correct, NQ, math (GSM8K -3.0, SVAMP -4.2), code and chat
  loss all lower; TriviaQA's score ties only because it answers less. Not adopted.
- The model was pretrained causally, and switching how prompts are read costs more than one SFT gives back: val loss
  starts at 1.76 (against 1.58 causal) and ends at 1.59, still above the causal pilot. The benefit, if any, needs the
  pretraining objective to match (research item: bidirectional pretraining).
- Cost: SFT 26% slower (no flash attention with a custom mask), and the uncached evaluation took 4.7 h because tool
  output went in one token per forward pass; chat.py now feeds it at once (62 of 64 TriviaQA replies identical to the
  cached path, as fast).

## Research: how much QA is lost to search (`query_study.py`)

The first research question, bridging from the time-limited model: when the model answers a factual question it
searches with the question and reads BM25's top 3 Wikipedia passages, so it can only answer from those. How often do
they contain an accepted answer, and how much would other searches find? First 1,000 TriviaQA and NQ validation
questions each (the QA evals' questions), answer found by string match (`qa.find_answer`).

| Search | TriviaQA | NQ |
|---|---:|---:|
| The question, top 3 (what the model does) | 49.7% | 37.7% |
| The question, top 5 | 54.8% | 43.9% |
| The question, top 10 | 60.6% | 52.5% |
| The question, top 20 | 66.1% | 60.4% |
| Named spans as phrases plus rare words, top 3 | 38.3% | 20.8% |
| Named spans against titles only, top 3 | 19.2% | 0.4% |
| Two searches: the question's top 3 and the named spans' top 3 | 54.4% | 40.2% |
| Any of the three top-3 searches | 56.1% | 40.2% |

(Named spans: capitalized runs, quoted text, numbers; 85% of TriviaQA questions have one, 12% of NQ's lowercase ones.)

- Half of TriviaQA's answers and 62% of NQ's never reach the model. With the final model answering 10.2% of TriviaQA
  correctly, reading turns about one in five of the searches that do find the answer into a correct answer; both
  limits multiply.
- The answers are mostly there to be found: BM25's top 20 holds 66% and 60%, 16 and 23 points more than its top 3.
  The problem is ranking more than wording.
- Rewording the query by rule does no better than reading further down the same results: a second, entity-focused
  search adds 4.7 and 2.5 points, about what the top 5 adds (5.1, 6.2) with one search.
- So the promising direction is choosing what to read, not rewriting what to search: a search tool that lists more
  results (titles and a short snippet) and an `open` call for the one to read, trained on which result holds the
  answer. The model's 1,024-token context fits about 5-6 full passages, so reading all 20 isn't an option.

A results list (`open_study.py`): BM25's top N for the question, each shown as its title and the 20-word window with
the most question words (a query-biased snippet), from which the model would open the passages to read.

| | TriviaQA, list of 10 | TriviaQA, list of 20 | NQ, list of 10 | NQ, list of 20 |
|---|---:|---:|---:|---:|
| An answer in BM25's top 1 / 2 / 3 passages | 37.4 / 45.0 / 49.6% | | 25.0 / 32.2 / 37.7% | |
| An answer somewhere in the list (perfect choice) | 60.5% | 66.1% | 52.4% | 60.4% |
| An answer inside a snippet (answerable from the list alone) | 38.4% | 46.3% | 24.1% | 31.0% |
| Top 1 / 2 / 3 after reranking by snippet and title overlap | 33.6 / 40.5 / 45.9% | 32.1 / 40.0 / 45.3% | 23.7 / 31.5 / 37.7% | 22.7 / 30.7 / 36.9% |
| The list's length in the model's tokens | 418 | 844 | 413 | 835 |

- A list of 10 fits the context with a passage opened from it (about 420 tokens), and a perfect choice from it would
  find an answer for 60.5% / 52.4% of questions against today's 49.6% / 37.7%: up to 11 and 15 points of headroom.
  A list of 20 adds 6-8 more but takes 840 tokens, too many.
- The snippets alone show an answer for 38% of TriviaQA and 24% of NQ, so many questions could be answered from the
  list without opening anything.
- Word overlap doesn't rank better than BM25 (it's worse at every cutoff), which is expected: BM25 already ranks by
  words. Whatever choosing adds has to come from judging meaning, which is what training would have to teach.

## Research: a results-list search tool (`sft-listpilot-v3`)

The search tool returns BM25's top 10 as a title and a query-biased 20-word snippet each; `open(k)` returns result k's
passage (search.py; generation and SFT follow the model config's `search_list`). Demonstrations (`qa.py --list_demos`)
for 115k TriviaQA/NQ training questions sft-v3 didn't use: answer from the list when a snippet shows an accepted answer
(35%), otherwise open the first result whose passage holds one and answer (23%), otherwise abstain (42%). SFT from
sft-v3 with the reading pilot's replay and settings (1,168 steps, 50 min), against the reading pilot.

| | sft-v3 | sft-readpilot-v3 (3 passages) | sft-listpilot-v3 (list + open) |
|---|---:|---:|---:|
| TriviaQA: correct / abstain / wrong (score) | 14.6 / 68.1 / 17.3 (-0.027) | **17.2** / 67.3 / **15.4** (**+0.018**) | 16.0 / 47.8 / 36.3 (-0.203) |
| NQ: correct / abstain / wrong (score) | 3.5 / 80.6 / 15.9 (-0.124) | 5.8 / 80.0 / **14.2** (**-0.084**) | **6.0** / 41.0 / 53.0 (-0.469) |
| Replies that open a result / opened passage holds an answer | | | TriviaQA 31.7 / 12.2%, NQ 56.3 / 14.0% |
| GSM8K / SVAMP | 34.6 / 54.0 | 31.1 / 53.7 | 32.0 / 55.3 |
| Chat val loss | 1.5796 | 1.5783 | 1.5747 |

The first 400 TriviaQA replies, by what the model did:

| | Correct | Wrong | Abstain |
|---|---:|---:|---:|
| Answered from the list | 30 | 46 | |
| Opened a result, then answered | 17 | 127 | 5 |
| Abstained without opening (the list held an answer for 50) | | | 175 |

- No more correct answers than three passages (16.0% against 17.2% on TriviaQA, 6.0% against 5.8% on NQ), and more
  than twice the wrong ones: precision falls from 53% to 31% on TriviaQA.
- The demonstrations taught "opening means answering": they open only a result that holds the answer, so the model
  answers after 144 of 149 opens, and 127 of those are wrong. Only 38% of its opened passages hold an answer on
  TriviaQA (25% on NQ), about BM25's top-1 rate (37%), so its choice from the list isn't better than taking the first.
- What a second version needs: demonstrations that open the top result even when it lacks the answer and then
  abstain or open the next (so checking is part of the behavior), and a judge of the choice better than this model's
  snippets-only reading; RL with reward for opening a result that holds the answer would train the choice directly.

**Version 2, open, read, decide (`sft-listpilot2-v3`, `qa.py --list_demos=2`):** every demonstration opens a result
first (the one whose snippet shows an answer, else the top one), answers if its passage holds one, else opens the next
and answers or abstains: 54,968 answer after reading, 60,032 abstain after reading two. Otherwise the same as version 1
(SFT 88 min, slowed by CPU load near 12).

| | sft-readpilot-v3 (3 passages) | version 1 | version 2 |
|---|---:|---:|---:|
| TriviaQA: correct / abstain / wrong (score) | **17.2** / 67.3 / **15.4** (**+0.018**) | 16.0 / 47.8 / 36.3 (-0.203) | 15.5 / 62.2 / 22.3 (-0.068) |
| NQ: correct / abstain / wrong (score) | **5.8** / 80.0 / 14.2 (-0.084) | 6.0 / 41.0 / 53.0 (-0.469) | 1.6 / 92.8 / **5.6** (**-0.040**) |
| Opens a result / first opened passage holds an answer | | TriviaQA 31.7 / 12.2%, NQ 56.3 / 14.0% | TriviaQA 99.1 / 39.4%, NQ 99.7 / 23.9% |
| GSM8K / SVAMP | 31.1 / 53.7 | 32.0 / 55.3 | 28.1 / 53.1 |

- Checking fixes most of version 1's wrong answers (TriviaQA 36.3% to 22.3%), but correct answers don't rise above
  three whole passages on either set (15.5% against 17.2% on TriviaQA; NQ collapses into abstaining, 1.6%).
- The first opened passage holds an answer 39.4% of the time on TriviaQA against BM25's top-1 rate of 37.4%: the model
  picks about as well as taking the first result. On NQ (23.9% against 25.0%) not even that.
- Conclusion for this direction at 84M: a results list doesn't beat handing over three passages. The headroom the list
  study found (an answer within the top 10 for 60.5% / 52.4%) is real, but this model can't judge from a snippet which
  result holds it, so it reads top results and pays for the extra format. Picking needs either a stronger judge (a
  learned reranker, or RL on the choice, with reward for opening a result that holds the answer) or a bigger model.


## Research: can a teacher with privileged context assign token-level credit? (`credit_study.py`)

**Summary of the whole line (closed).** RL's reward says a reply failed, not where; every way tried of saying where:

| signal | finds the mistake? | in training |
|---|---|---|
| teacher log-probs (the model with the worked solution in context) | AUROC 0.71 on real replies; 27-40% of planted bugs | collapsed every time: the signal mostly measures resemblance to the reference's style (a shuffled control trains fine) |
| the same with only the answer in context, or self-critique at 135M-1.7B | no (answer: no information use against a wrong-answer control) | not run |
| Monte Carlo prefix values (4 continuations per program line) | 96% / 87.5% of number / operator bugs | stable, within noise of plain GRPO (38.8 / 57.4 at 100 steps), 2.4x the time |
| rationalization: the answer as a hint, or the failed attempt + answer | our model: no (0-15% vs 18% for fresh samples); Llama-3.1-8B: no; Gemma-2-9B: yes (38% vs 11%) | not run for ours |
| Gemma-2-9B fixing our programs, told the answer | 96-98% of planted bugs, ~1.1 lines changed; 37-49% of real mistakes fixed, mostly in 1-2 lines | corrections in the vote SFT, or as a separate SFT pass: within noise of controls, for 1.7 h of budget; taught as reworks, our model doesn't learn to rework (2.8% vs 16.7%) |

A larger model told the answer can locate and repair our model's mistakes, the "check the back of the book and rework"
loop; at 84M the model can neither do the rework itself nor measurably learn from a few hundred repaired replies.

A diagnostic for RESEARCH.md RL item 6, before any training. The final model (rl-vote-read-r1-v3) sampled 4 replies at
T=1.0 to each of 300 GSM8K training questions: 480 right, 720 wrong. Each reply's own tokens (sampled, not tool output,
and not the final `#### answer`) were scored by the same model under the question alone (the student) and under the
question plus privileged context (the teacher): GSM8K's worked solution, or only the correct answer. delta = teacher
log-prob minus student log-prob, per token.

| Teacher's context | Separates right from wrong (AUROC of a reply's mean delta) | delta in wrong replies: unfamiliar numbers' digits / other digits / other tokens | Wrong reply's lowest-delta token is an unfamiliar number's digit (chance) |
|---|---:|---:|---:|
| Worked solution | **0.80** | **-0.72** / -0.41 / -0.17 | **21.9%** (5.6%) |
| Correct answer only | 0.60 | -0.05 / -0.03 / -0.01 | 13.4% (5.6%) |

(Unfamiliar numbers: numbers in neither the question nor the reference solution, a proxy for where a wrong reply goes
wrong, since the model's Python solutions take their constants from the question. 247 wrong replies have one.)

- Shown the worked solution, the model's per-token judgment carries real credit information: it tells a wrong reply
  from a right one without seeing the final answer (AUROC 0.80), disagrees most on unfamiliar numbers (-0.72 per
  token against -0.17 for ordinary tokens), and puts its single strongest objection on one 3.9 times as often as
  chance would.
- The answer alone is nearly useless as context (AUROC 0.60, deltas a twentieth the size): an 84M model can't work
  back from the answer to which step is wrong, but it can compare against a worked solution.
- Not clean credit: the teacher also marks down numbers it does recognize (-0.41) and some right replies (mean
  -0.09), partly preferring its own wording to a different correct path. A training loss would need to keep that
  from pushing every reply toward the reference's phrasing (mixing with the outcome reward, or counting only
  wrong replies' tokens).
- Worth a training test: math RL from the same start with the per-token signal added (delta as a token-level
  advantage, or reverse KL to the reference-conditioned teacher), against plain GRPO at equal steps.

### Training test: token-level credit in math RL (`rl.py --credit_lambda`)

Math RL from `sft-vote-read-r1-v3` with the current model's last-stage config (100 steps, 32 problems × 16 replies,
lr 2e-5, seed 1337), with each wrong reply's negative advantage redistributed over its tokens. A frozen copy of the
starting model scores each sampled token under the question alone and under the question plus GSM8K's worked solution
(the diagnostic's template); delta is the difference, w = (mean delta - delta) / std delta over the judged tokens (sampled,
before the final `####`), and each token's advantage is A · max(0, 1 + λw), rescaled so the reply's total blame is
unchanged. Right replies keep a flat advantage. λ = 1. Two extra forward passes per wrong reply, about 2-3 s of a
16-20 s step.

| | step 50 GSM8K / SVAMP (full) | step 100 GSM8K / SVAMP (full) | Python calls per reply at step 30 / 50 |
|---|---:|---:|---:|
| start (`sft-vote-read-r1-v3`) | 37.0 / 58.0 | | 1.0 |
| plain GRPO (rl-vote-read-r1-v3, the current model) | | 39.7 / 56.6 | 1.0 / 1.0 |
| plain GRPO, rerun (rl-control-rerun) | 38.5 / 57.1 | 40.3 / 54.5 | 1.0 / 1.0 |
| credit, every sampled token judged (rl-credit-l1, stopped at step 24) | | | 0.2 at step 13 |
| credit, tool syntax not judged (rl-credit-nofence-l1) | **0.8 / 0.7** | **12.4 / 25.7** | 0.3 / 0.0 |

- **Both credit runs collapsed.** The first broke within 13 steps: reward fell from +0.30 to +0.08, replies grew from
  85 to 205 tokens and Python calls fell from 1.0 to 0.2 per reply. The cause was the code fence: shown a prose
  solution, the teacher finds opening a Python block unlikely in every reply, so the fence was the most-blamed token
  in 30% of wrong replies (4.8x the average blame), and RL taught the model to stop using the tool.
- **Not judging the fence and `<<` only delayed it.** On 276 wrong replies from the start checkpoint this version's
  most-blamed token is an unfamiliar number 16.5% of the time against 6.0% chance (13.2% with the fence judged; a
  correct reply from the same group as the teacher's reference instead: 4.4%, chance level, since the teacher then
  objects to wherever the wording departs from that reply). In training it held to step 20, then took the same path:
  replies stopped ending (92% at step 20, 4% at step 50), the tool went unused, and with almost no group getting a
  right answer by step 40 there was nearly no signal to recover with. Partial recovery by step 100.
- **Reading:** the per-token signal is informative on average (the diagnostic stands) but is the wrong thing to
  multiply into the advantage. It concentrates a wrong reply's push-down onto a few tokens at 5-7x, and the most-blamed
  tokens are disproportionately ones that make the reply's *form* unlike a prose solution, not its mistake. Pushing
  hard on those tokens of on-policy samples moves probability to whatever the model does instead, here rambling
  prose that never ends; nothing in the reward catches it until correctness has already gone. Plain GRPO's flat
  push spreads the same blame thinly and never touches the format.
- Run-to-run noise from the two plain runs: 0.6 points on GSM8K and 2.1 on SVAMP at step 100. The plain rerun took
  45 min against 26 for the original under CPU contention (load ~10 from other jobs); the collapsed credit run 61 min,
  mostly from its 300-token replies.
- **Where the credit weighting breaks GRPO's balance** (one batch from the start checkpoint: 64 problems × 16, 400
  wrong replies, 52k trained tokens). Under plain GRPO a token used alike in right and wrong replies gets a net push
  of about zero, since a group's advantages sum to zero (` result` +0.007 per use, ` /` +0.003, ` *` +0.010). Under the
  credit rule the net push per 1,000 trained tokens goes from +0.4 to -1.4 on operators and -2.9 to -3.6 on digits,
  and from -6.9 to -4.4 on everything else, so format tokens as a whole are pushed down less, not more. Two
  tokens take most of it: ` /` (+0.003 to -0.207 per use) and ` (` (-0.009 to -0.202), about 5x the next. The teacher's
  blame is often in the right place in a reply (a wrong division or grouping), but a token-level push turns "this
  division was the mistake" into "divide less", which correct replies need; plain GRPO cancels it because right
  replies use ` /` as often. (Not shown: the step from fewer divisions and parentheses to the unending prose.) So a
  fix has to keep each token type's net credit change near zero across the batch (center the extra blame per token
  type, or reweight right replies' tokens symmetrically), and confining the reweighting to digits and operators
  would make it worse.
- **Symmetric credit doesn't restore the balance; the operator blame is mostly the teacher's style bias.** Extending
  the rule to right replies (`--credit_symmetric`: credit 1 + λz, so tokens the solution makes more likely take more
  of a right reply's credit) makes the same batch worse: ` (` -0.28 and ` /` -0.23 per use. The teacher's standardized
  delta z is as low in right replies as in wrong ones, ` (` -2.75 vs -1.48 and ` /` -0.90 vs -1.16 (`result` -0.36
  vs -0.22, ` *` -0.21 vs -0.30), so their blame was a dislike of the reply's form (GSM8K's prose rarely groups with
  parentheses), not a sign of mistakes. The part that does differ by outcome is small: about 0.2 lower z in wrong
  replies on ` +`, ` -`, ` /` and digits. No training run, since the rule failed the balance check that was its gate.
  Any further version has to subtract each token type's typical z (from right replies, or a running mean) so only
  the outcome-specific part is left, and that part is a fifth the size of what the runs above trained on.
- **A per-token baseline mostly removes the bias and keeps the localization** (same batch; each token type's mean
  delta in the batch's right replies subtracted before standardizing, all replies' mean for types with fewer than 5
  right uses). A wrong reply's most-blamed token is an unfamiliar number 23.1% of the time against 22.2% without the
  baseline (chance 6.3%, 117 replies). Net push per use, plain / symmetric / symmetric debiased: ` (` -0.009 / -0.281 /
  +0.025, ` /` +0.003 / -0.231 / +0.003. The debiased symmetric rule leaves its own smaller drift, upward: ` +`
  +0.044 to +0.118, ` result` +0.007 to +0.085, operators as a whole +0.4 to +1.9 per 1,000 tokens. Debiased wrong-only
  halves the raw rule's change but keeps ` /` at -0.12. The baseline here is in-sample (the same batch it corrects); in
  training it would come from a running mean, so noisier.
- **Debiased symmetric credit collapsed too, by repetition** (`rl-credit-sym-debias-l1`: `--credit_symmetric
  --credit_debias`, running baseline with decay 0.9). Healthy to step 18 (reward +0.23 to +0.38, ~90 tokens, 1.0
  calls), then reward fell to +0.06 and replies grew to 190 tokens; the format guard stopped it at step 23 (62% of
  replies ending), GSM8K 3.6% / SVAMP 6.4%. Its samples repeat a line (`total = total + 48` nine times, then
  garbage). That is the upward drift the balance check showed on ` +` and ` result`. Three rules, three imbalances on
  common tokens (the fence down, ` /` and ` (` down, ` +` and ` result` up), three collapses within about 20 steps:
  plain GRPO's per-token-type balance holds exactly in expectation, any reweighting correlated with token identity
  breaks it, and the imbalance compounds because common tokens appear many times in every reply. Making it smaller
  isn't enough; it has to be zero. `--credit_center` makes it zero by construction: it subtracts each token type's
  mean extra term (token advantage minus its reply's) over the step's trained tokens, so each type's net push is
  plain GRPO's and credit only moves blame between occurrences of the same token.
- **Centering doesn't save it, and a shuffled control shows the teacher's signal is the cause.**

  | run (all λ=1, symmetric, debiased, format guard) | outcome | step 50 GSM8K / SVAMP | step 100 GSM8K / SVAMP |
  |---|---|---:|---:|
  | `rl-credit-centered-l1` (`--credit_center`) | guard stop at step 20 (66% ending, 182 tokens) | | 5.3 / 7.1 at step 20 |
  | `rl-credit-shuffled-l1` (centered, delta shuffled within each reply) | healthy all 100 steps (1.0 calls, 99-100% ending) | 39.2 / 55.6 | 40.6 / 52.6 |
  | plain GRPO, rerun | | 38.5 / 57.1 | 40.3 / 54.5 |

  With every token type's net push equal to plain GRPO's, the real signal still collapsed by step 20. The same
  multipliers with the teacher's information removed (each reply's delta shuffled among its judged tokens) trained
  like plain GRPO, within noise at both evals. So neither the reweighting's size nor its effect on token
  frequencies is the problem; where the teacher puts credit is. A guess at the mechanism, untested: the credit pulls
  every reply toward continuations the reference makes likely, which is a pull toward the reference's step-by-step
  form at the level of whole contexts (the repeated `total = total + x` lines look like a prose solution's
  running sums), and nothing per-token can cancel that. If so, the reference has to be in the reply's own format:
  TinyGSM's problems come with Python solutions in exactly the form the model writes.
- **A reference in the reply's own format is worse** (`credit_code_study.py`, start checkpoint, 64 problems × 16).
  On TinyGSM RL problems with TinyGSM's Python solution as the reference: AUROC 0.66, and a wrong reply's most-blamed
  token is an unfamiliar number 1.0% of the time, below the 6.6% chance; ` solution` takes the top blame in 41% of
  wrong replies (the model writes `def solution():`, the reference `simple_math_problem`), then variable names that
  differ from the reference's (` coverage`, ` spent`). Shown code in its own format, the 84M teacher checks the reply
  against the reference's wording, as with a correct sibling. On GSM8K problems in the same run, the prose reference
  gives AUROC 0.71 and 13.3% (chance 5.4%), and the answer alone 0.61 and 12.4% with less style bias (mean |z| in
  right replies 0.16 vs 0.25), since there is no text to copy; on TinyGSM the answer alone is at chance (6.9%). An
  84M teacher can compare against a reference but not check a step, which points to a stronger teacher.
- **A stronger outside teacher is worse** (`credit_teacher_study.py`: SmolLM2-1.7B base, delta computed inside it on
  its own tokens and spread onto ours by character overlap; the same 720 GSM8K replies). With the prose reference:
  AUROC 0.61 against our 84M model's 0.71, and a wrong reply's most-blamed token is an unfamiliar number 9.7% of the
  time against our 13.3% (chance 5.4%). Its style bias is larger (mean |z| in right replies 0.42 vs 0.25) and its
  outcome signal smaller (0.10 vs 0.17): it blames indentation, `():` and digits alike. Answer-only is inverted
  (AUROC 0.41) and blames `python`, `def` and `>>>`. A base model that never saw the chat-plus-tool format mostly reacts
  to the context changing which format it expects; the self-teacher shares the reply's format by construction, which
  is worth more here than 20x the parameters. 0.17 s per reply (three passes), about 50 s a training step.
- **Self-judged credit doesn't improve with scale in base models** (`selfcritique_scaling.py`). Each SmolLM2 base model
  answers GSM8K and SVAMP training problems few-shot in its own prose format and judges its own answers (delta with
  vs without the reference: GSM8K's solution, SVAMP's equation and value), on groups with both right and wrong answers.

  | model | GSM8K / SVAMP accuracy | answers judged (right / wrong) | AUROC | most-blamed is an unfamiliar number (chance) |
  |---|---:|---:|---:|---:|
  | SmolLM2-135M (200 + 200 problems × 16) | 1.4 / 2.2% | 115 / 1,261 | 0.49 | 6.4% (15.2%) |
  | SmolLM2-360M (200 + 200 × 16) | 1.8 / 4.3% | 198 / 2,090 | 0.52 | 8.2% (13.9%) |
  | SmolLM2-1.7B (100 + 100 × 8) | 17.0 / 35.6% | 389 / 587 | 0.50 | 5.8% (13.9%) |
  | our 84M model, own format (prose reference) | | 720 judged | 0.71 | 13.3% (5.4%) |

  No signal at any size. The scoring works: shown the reference, 1.7B raises the reference's own log-prob from -22.7
  to -7.4, but a copy with a wrong final number almost as much (-34.9 to -18.1). Delta measures how much an answer's
  wording overlaps the reference, and bigger base models copy from context harder (1.7B's most-blamed tokens are
  ` x`, `Let`, `Since`: its own words that GSM8K's reference doesn't use). Our model's 0.71 comes from writing every
  reply in one fixed format, where overlap with the reference and correctness line up better. This says nothing
  about trained reasoning models asked to critique explicitly, which is a different method; it does say the
  log-prob difference itself is a copying measure, at every size tested here.
- **Monte Carlo prefix values** (`mc_credit_study.py`: from the start of each program line of a wrong reply, 8
  continuations sampled and their programs run; a line's credit is the drop in success rate across it). On the same
  GSM8K replies, 98 wrong replies with a line holding an unfamiliar number: the largest-drop line holds one 43.9% of
  the time, the teacher's lowest-z token's line 54.1%, chance 23.9%. In 13% every continuation failed from the first
  line, so no line is blamed; continuations from the program's start succeed 31% of the time. 17,328 rollouts took
  132 s, 0.37 s a wrong reply, about 110 s more per training step. The yardstick favors the teacher, though: a number
  absent from the reference is the mismatch a copying teacher detects, while the Monte Carlo drop measures cause (a
  wrong operator in a line of familiar numbers, or a legitimate new intermediate value, splits the two). Planted bugs
  in correct replies would give exact error lines.
- **With the wrong line known, Monte Carlo finds it and the teacher mostly doesn't** (`planted_bug_study.py`: one
  edit to one assignment line of a correct reply's program, kept if the output changes; tool output and answer
  rewritten; 8 continuations per line start).

  | planted bug (200 each) | Monte Carlo (largest drop) | teacher (lowest-z token's line) | chance | success rate just before / after the line |
  |---|---:|---:|---:|---:|
  | a number made unfamiliar (n+1) | **96.0%** | 27.0% | 16.9% | 74.4% / 0.5% |
  | an operator swapped (`*`↔`/`, `+`↔`-`) | **87.5%** | 40.5% | 16.9% | 78.8% / 2.1% |

  The success rate falls off a cliff at the bad line, so the largest drop finds it. The teacher is weak even on the
  unfamiliar numbers, so its edge on natural replies above came from the yardstick. Planted bugs flatter Monte
  Carlo, being single faults in otherwise correct programs; natural wrong replies often fail from the first line
  (13% with no drop, 31% mean starting success). 19,600 rollouts in 143 s. For training, a binary search for the
  drop (about 3 cuts instead of 6) with 4 continuations each would cost about 12 rollouts per wrong reply, roughly
  25-30 s more per step.
- **Distillation teachers screened on planted bugs** (`distill_screen.py`, 150 number and 150 operator bugs). Margins at
  the bug's first token (original minus planted, teacher vs student) favor the student for every informative context,
  and stay negative against a placebo context ("This is a math word problem.", KL to the student 0.009); but the
  placebo shifts the distribution a tenth as much as the informative contexts (0.04-0.14), and a bigger shift lowers
  the student's own sampled tokens by regression alone, so the margins need a wrong-information control (the same
  template with a wrong answer or another problem's solution) to read. Focus (KL at the bug over KL at other
  positions; no sampling bias, since it compares whole distributions): the answer-only templates 0.08-0.20, so the
  teacher told the answer changes its predictions 5-10x less at the bug than elsewhere, and distilling toward it would
  pull mostly where nothing is wrong; prose 1.76 and prose_code 2.22 on operator bugs (0.12 and 0.26 on number bugs).
- **Monte Carlo credit run, first attempt** (`rl-mc-a05`, α=0.5): healthy to step 43 (reward +0.29 to +0.44, ~100
  tokens, 95-97% ending), then out of GPU memory: generate keeps a full-context KV cache and decode graphs for each
  batch size it sees, and each step's rollout count left a new remainder. Fixed by padding rollouts to whole batches.
- **Monte Carlo line credit trains stably but doesn't clearly help** (`rl-mc-a05-v2`, `--mc_alpha=0.5 --mc_k=4`,
  rollouts padded to whole batches). Healthy all 100 steps (reward +0.33 to +0.47, 75-99 tokens, 95-100% ending);
  a line was blamed in about two thirds of wrong replies.

  | | step 50 GSM8K / SVAMP (full) | step 100 GSM8K / SVAMP (full) |
  |---|---:|---:|
  | Monte Carlo credit | 39.6 / 59.2 | 38.8 / 57.4 |
  | plain GRPO, rerun | 38.5 / 57.1 | 40.3 / 54.5 |
  | plain GRPO (rl-vote-read-r1-v3) | | 39.7 / 56.6 |
  | shuffled credit (control) | 39.2 / 55.6 | 40.6 / 52.6 |

  Standard errors are about 1.4 (GSM8K) and 1.6 (SVAMP) points and the two plain runs differ by up to 2, so SVAMP's
  +1 to +3 and GSM8K's -1 to -1.5 at step 100 are within noise. Unlike every teacher-based rule it doesn't collapse,
  consistent with it measuring cause rather than resemblance; but moving half of a wrong reply's blame onto the
  right line doesn't buy accuracy in 100 steps here. 63.4 min against 45 for the plain rerun under the same CPU load.
- **Wrong-information control for the distillation teachers** (`distill_screen.py --wrong`, 150 planted bugs of each
  kind, the variable kind a reference swapped for another variable defined earlier). Each template with this
  problem's information against the same template with the next problem's; at the bug's first token, how often the
  margin (original minus planted token) is larger with the right information, and by how much on average:

  | teacher | numbers | operators | variables |
  |---|---:|---:|---:|
  | answer only | 47% (+0.11) | 51% (+0.01) | 49% (-0.02) |
  | prose solution | 50% (+0.35) | **64% (+0.67)** | 42% (-0.23) |
  | prose solution + "write a Python function" | 49% (+0.45) | **68% (+0.63)** | 45% (-0.06) |

  The answer alone carries no information the model uses at the bug: right and wrong answers give the same margins.
  The prose solution helps on operators, a little on average on numbers (a few large gains among as many small
  losses), and not on variable swaps, where the right solution does slightly worse than another problem's. In all
  three, the teacher's top token at the bug is the original one 83-100% of the time with either information, since
  the student already prefers it in a correct reply's context.
- **Rationalization (STaR) and self-correction don't beat resampling** (`rationalize_study.py`, start checkpoint). Of
  300 GSM8K training problems, 78 had no right answer in 16 samples. For those, 16 more samples per condition; a
  sample counts if its final answer and its program's output are right and the program doesn't hard-code a number:

  | condition | problems with a counted sample | samples counted | final answer right (any program) | hard-coded, rejected |
  |---|---:|---:|---:|---:|
  | plain prompt again | **18.0%** | 1.8% | 2.2% | 1 |
  | answer as a hint (STaR) | 15.4% | 1.1% | 9.9% | 8 |
  | failed attempt + answer, "correct the solution" | 0.0% | 0.0% | 2.5% | 6 |

  Told the answer, the model writes it after `####` four times as often, but its programs don't compute it any more
  often: it copies the hint into the final line rather than reasoning toward it, and hard-codes it eight times. Given
  its own failed attempt it never produces a verified correction. Sixteen fresh samples already solve 18% of the
  never-solved problems, which plain rejection sampling (majority-vote distillation, RL) already uses.
- **At 9B, rationalization works; at 84M and with Llama-3.1-8B it doesn't** (`llm_study.py`, GGUF models through
  llama.cpp, step-by-step prose, '#### n'; 500 GSM8K training problems, 3 first tries each at T=1.0, 320 tokens,
  then 6 samples per prompt on the problems with none right). A sample counts if its final answer is right, every
  explicit calculation in the working is right, the answer is the value of one of them, and the working doesn't cite
  the answer as given (the looser first check, the answer after any '=', let Gemma's '30 - 12 - 19 = 59' through):

  | | Llama-3.1-8B-Instruct | Gemma-2-9B-it |
  |---|---:|---:|
  | first-try accuracy | 65.6% | 85.3% |
  | problems never right in 3 tries | 59 | 37 |
  | solved again, plain prompt | 69.5%* | 10.8% |
  | solved again, answer as a hint | 71.2%* | **37.8%** |
  | solved again, failed attempt + answer | 23.7%* | 35.1% |

  \* looser check (replies weren't saved for re-scoring). Llama's "hard" problems were mostly unlucky: fresh tries
  solve 70% of them, and the hint adds one problem. Gemma's are hard (fresh tries solve 11%), and the hint solves 10
  that fresh tries never do, against none the other way (sign test p = 0.002); its own failed attempt plus the answer
  solves 11 against 2 (p = 0.02). Requiring the answer to be the last calculation leaves 35.1% / 27.0% / 10.8%. Most
  hint solutions read as ordinary working; the rest reach the answer as an intermediate and end elsewhere.
  Self-critique also rises with size but still doesn't localize: AUROC of mean delta, right vs wrong replies, 0.62
  (Llama) and 0.68 (Gemma), against 0.49-0.52 at 135M-1.7B, while the lowest-z token lands on an unfamiliar number
  5.3% and 5.8% of the time against chance 4.0% and 6.8%. Mistral-7B-Instruct-v0.1's GGUF (format v2) doesn't load.
- **Gemma-2-9B finds and fixes planted bugs in our model's programs** (`gemma_fix_study.py`). 150 of our model's
  correct replies (program output verified) get one planted bug each; Gemma, greedy, sees the problem, the buggy
  program, its wrong output and the correct answer, and writes the fixed program (476 s for all 150, about 3 s each):

  | bug | fix runs to the right answer | edits the planted line | first change is the planted line | restores the original line | lines changed |
  |---|---:|---:|---:|---:|---:|
  | number | 92% | 96% | 94% | 88% | 1.04 |
  | operator | 88% | 98% | 96% | 78% | 1.12 |
  | variable | 88% | 96% | 88% | 88% | 1.14 |

  As accurate at locating the bug as Monte Carlo prefix values (96% / 87.5% on number / operator bugs), on variable
  swaps too, at one call instead of k rollouts per line, and it supplies the replacement. Planted bugs are one-line
  and easy to spot given the wrong output; our model's own mistakes are not.
- **On our model's real mistakes, Gemma's fix is verified half the time, usually as a one- or two-line edit**
  (`gemma_fix_study.py real`). 238 wrong replies (one per problem, 300 GSM8K training problems not used above, the
  program runs but its output isn't the answer), same prompt: 48.7% of fixes run to the right answer, none by
  hard-coding it; 31.1% of all replies get a verified one-line fix and 45.8% one of at most two lines (programs
  average 7.5 lines). 1,047 s for 238, about 4.4 s each, so about 9.5 s per usable (at most two-line) correction.
  Typical fixes: `boxes = cookies / cookies_per_tray` to `cookies // 60`; `aitana = jayda * (2/5)` to
  `jayda * (2/5) + jayda` ("2/5 times more"); `needed = a - b` to `flavors - (a + b)`.
- **Correction and rework rounds** (`training_runs/fixchain_pipeline.sh`). Both from rl-vote-read-r1-v3, against vote
  round 2 from the same checkpoint (same SFT mix with vote-read-r2, same settings, 50 RL steps). Shared data: the
  model's wrong replies to GSM8K training problems 0-2699 (1,355 with a program that runs), fixed by Gemma-2-9B (36.5%
  right, not hard-coded); 396 fixes of at most two lines kept after the hard-coding check. 101.7 min (Gemma 100.8),
  counted in both lineages by budget.py.
  - A, correction: the fixed replies under the plain question, added to the vote SFT.
  - B, rework: the same fixes as question + our wrong reply + the answer -> the fixed reply.

  | | sft (GSM8K / SVAMP) | after 50 RL steps | post-training time |
  |---|---:|---:|---:|
  | vote round 2 (rl-vote-read-r2-50-v3) | 39.1 / 56.9 | 40.3 / 53.9 | 21.6 h |
  | A, correction (rl-fix-r2-50-v3) | 39.3 / 56.7 | **42.1** / 54.9 | 23.4 h |
  | B, rework (sft-rework-r2-v3) | 38.7 / 56.1 | | 23.1 h |

  A's SFT checkpoint matches vote round 2's; after RL it's 1.8 points higher on GSM8K (standard error 1.4 each), the
  best GSM8K so far but within the spread of RL reruns from one checkpoint (38.5-40.3), for 1.8 h more of the budget.
  B doesn't teach reworking: on 300 GSM8K training problems never used above (5000+), of the 72 with no right answer
  in 16 samples, its reworks verify on 2.8% against 16.7% for fresh samples and 20.8% with the answer as a hint (A's
  checkpoint: 1.3%, 18.7%, 17.3%). Told the answer in the rework format, it writes the answer after '####' more often
  (6.6%) but its programs don't compute it. So the self-rework loop (STaR on the model's own reworks) wasn't run.
- **A separate SFT pass over the corrections doesn't help either.** From vote round 2's final model (40.3 / 53.9), one
  epoch over the 396 corrections alone (7 steps of 8 rows, lr 5e-5) against the same pass over 396 of the model's own
  vote examples: GSM8K / SVAMP 41.8 / 52.5 against 41.2 / 53.8, chat val loss 1.5885 against 1.5891 (from 1.5894).
  Any short extra pass adds about a point of GSM8K; the corrections add nothing over that, at 23.3 h of budget
  against 21.6 h.
  Nothing else moves (corrections pass / control / start): TriviaQA correct 9.9 / 10.0 / 10.2% (score +0.056 /
  +0.057 / +0.059), NQ correct 1.7 / 1.7 / 1.8%, SQuAD reading correct 10.2 / 10.5 / 10.6%, retrieved reading 10.2 /
  10.2 / 10.4%, HumanEval 5.5 / 6.1 / 6.1%, MBPP 4.4% each.
- What could still work, untested: a per-token-type baseline on z as above,
  cap the multiplier near 2, or use the teacher as a reverse-KL target on the student's own tokens instead of
  as an advantage multiplier (on-policy distillation), with the outcome reward keeping the format honest. All of
  these need a guard on format drift (calls per reply, replies that end) before an eval would notice.

## GRPO refinements: dynamic sampling and several clipped updates per batch (`rl.py`)

RESEARCH.md RL item 7. Both from `sft-vote-read-r1-v3`, 100 steps of 32 problems × 16 replies, the plain runs'
settings, with the format guard on (it never fired). Full GSM8K / SVAMP at step 100:

| | GSM8K / SVAMP | training time |
|---|---:|---:|
| plain GRPO (rl-vote-read-r1-v3) | 39.7 / 56.6 | 26.3 min |
| plain GRPO, rerun (rl-control-rerun) | 40.3 / 54.5 | 45.2 min (CPU contention) |
| dynamic sampling (rl-dyn-v3) | 41.7 / 54.5 | 71.7 min |
| 2 epochs × 2 minibatches, clip [0.8, 1.28] (rl-ppo-e2m2-v3) | 39.7 / 54.9 | 59.9 min |

- **Dynamic sampling** (DAPO): groups whose 16 replies all get the same reward are dropped and more problems generated
  until 32 groups carry signal (up to two extra rounds). About half the groups give no signal, so most steps take a
  second round: 2.7x the plain run's time. GSM8K is 1.4 points above the better plain run (standard error 1.4), SVAMP
  the same; within noise, at well over twice the cost. At equal time it loses, since plain RL's gain comes in the
  first 50 steps.
- **Several clipped updates per batch** (PPO / DAPO clip-higher): four optimizer steps per batch on the clipped
  surrogate. Ties plain GRPO at 2.3x the time; the clip binds on about 0.1-0.2% of tokens at lr 2e-5, so the extra
  updates are close to on-policy and add little that one larger step wouldn't.
- Neither gets past the plateau: with the same problems and reward, better use of each batch doesn't raise the
  ceiling, which points to the model (or the reward's coverage of what it gets wrong), not the optimizer.

## Planted-bug game, phase 0: the detective (`detect_game.py`, `rl.py --tasks=math,detect`)

RESEARCH.md RL item 8. Each RL step plays 16 boards on top of the usual 32 math problems: a board is a GSM8K
training problem and one of the model's own right programs from an earlier step, clean (a third) or with one planted
bug (a number, operator or variable edit in one line that changes the output). The model replies with the program,
fixed or kept: 1 for a right output with exactly the right edit (only the planted line; none on a clean board), 0.5 for
a right output with other edits, 0 otherwise. (A first probe asked for "Line N: fix" and got that form once in 320
replies; the model rewrites the program instead, so that became the format.) From `sft-vote-read-r1-v3`, 100 steps,
56 min. Held-out check (`detect_eval.py`, greedy): 394 boards from right replies to GSM8K test questions, and 300 of
the model's real wrong programs (to be repaired without the answer):

| | buggy boards fixed exactly | clean boards kept | real mistakes repaired | GSM8K / SVAMP (full) |
|---|---:|---:|---:|---:|
| start (sft-vote-read-r1-v3) | 27.3% | 40.3% | 2.0% | 37.0 / 58.0 |
| plain RL (rl-vote-read-r1-v3) | 24.2% | 41.0% | 3.0% | 39.7 / 56.6 |
| math + detective (rl-detect-v3) | **72.3%** | **79.9%** | 1.7% | 38.2 / 54.2 |

The detective skill is learned (training reward 0.22 to 0.6-0.8) and holds on held-out boards, but it doesn't
transfer: real mistakes aren't repaired any more often, and GSM8K / SVAMP are at or below plain RL's (within noise).
Planted bugs carry tells real mistakes don't (a number found nowhere in the problem, an operator that breaks units),
and undoing an edit to a right program is a different skill from finding a misreading in one's own. Self-play is
closed here at this scale: phase 1 (a saboteur) and an Absolute Zero-style code proposer were not run.

## Speedrun ideas: a compiled loss, parallel blocks, Polar Express, NorMuon (35)

**Speed only, in 5-minute runs** of 19a/33a's 45-minute recipe (12×512, v1 data). These change how fast the same
training runs, not what it computes:

| Change | tok/s | Peak memory |
|---|---:|---:|
| Baseline (two runs) | 57,216 / 57,898 | 6.6 GB |
| `compile_loss`: the full-softmax head and loss compiled together (two runs) | 59,169 / 58,731 | 5.86 GB |
| `sampled_on_cpu`: sampled-softmax candidates picked with the batch on the CPU, no GPU sync per micro-batch | 58,066 | 6.6 GB |
| The same, on top of `compile_loss` | 59,157 | 5.86 GB |
| Next micro-batch built on a background thread | 55,644 | 6.6 GB |

- **The compiled loss is free speed:** it never builds the fp32 copy of the logits (1 GB per micro-batch), so the
  full-softmax phase (the last 15% here) runs about 18% faster and the run as a whole about 2.5% faster. The 24-hour
  recipe spends its last 20% in that phase at 1024 context, so it should gain at least as much there; not yet
  measured.
- CPU candidate selection is within noise (under 1%), and the background thread is slower, since it competes with
  the training loop for the GIL. The thread was removed; `sampled_on_cpu` stays, off.

**45-minute runs**, baseline with `compile_loss`, two seeds each, run alternately on one evening at a steady CPU load of
about 5 (a peer session's jobs). That load makes every run about 3% slower than 33a's nearly idle ones, so today's
baseline scores 1.1728 against 33a's 1.1701: compare within this table only.

| Run | Change | Weighted BPB | FineWeb-Edu | FineMath | Tokens | tok/s |
|---|---|---:|---:|---:|---:|---:|
| 35a | baseline | 1.1725 / 1.1731 | 1.2023 / 1.2036 | 1.1029 / 1.1017 | 160M | 59.3k |
| 35b | parallel attention + MLP: one RMSNorm, q/k/v and MLP-in as one matmul | 1.1788 / 1.1773 | 1.2084 / 1.2073 | 1.1098 / 1.1072 | 164-165M | 60.9-61.2k |
| 35c | Polar Express coefficients in Muon's orthogonalization | 1.1721 / 1.1731 | 1.2022 / 1.2036 | 1.1019 / 1.1019 | 159-160M | 58.9-59.3k |
| 35d | NorMuon: per-neuron second-moment normalization of Muon's update, β2 0.95 | **1.1720 / 1.1718** | 1.2020 / 1.2024 | 1.1020 / 1.1006 | 158-159M | 58.6-58.7k |

- **Parallel blocks lose 0.005** on both seeds despite 2.6% more tokens: at 48M parameters the MLP gains from reading
  the attention output of its own layer. PaLM found the quality cost vanishing only at 62B.
- **Polar Express ties** (-0.0002 on average): its singular values come out closer to 1 (0.87-1.13 against
  0.74-1.14 for the fixed quintic on random 512×2048 matrices), and that doesn't matter to training here.
- **NorMuon gains 0.0009 on average** (both seeds better, by 0.0005 and 0.0013) with 1.3% fewer tokens. That's a tenth
  of the 0.01 margin, the same size as free value residual's 45-minute gain (33), which didn't show at 3 hours.
  Not adopted. A candidate to carry into a 3-hour run together with other small gains, if a fourth base is trained.
- Accepted: `compile_loss` (free speed, same training). Code: `train.py --compile_loss --sampled_on_cpu
  --parallel_block --polar_express --normuon_beta2`.

**Follow-ups (36), one night at a load of about 1:**

- **`compile_loss` on the 24-hour recipe** (16×640, 1024 context and the mid-training mix for the last 20%), 5-minute
  runs: 33,133 / 33,115 tok/s against 32,499 (+1.9%), and peak memory 6.19 GB against 8.42, since the logits at 1024
  context are twice as large. (A first baseline run, 28,742, compiled its own graph inside its budget and is left out.)
- **The batch-size throughput gap is gone.** In 03 every batch-64+ run was 6% slower than batch 32, cause unknown.
  Now tok/s rises with gradient accumulation, as it should (3-minute runs, repeats agree to 0.1%): 51.4k at 1, 56.5k
  at 2, 59.6k at 4, 61.1k at 8. Whatever caused it went with the code of the time (AdamW, full softmax, no batch
  schedule). Closed without profiling.
- **NorMuon at 3 hours** (16×640 recipe, seed 1337, both with `compile_loss`): 1.1033 against 1.1043 for the
  same-night baseline (28b, the same recipe and seed months earlier, scored 1.1041). Every source is better, by
  0.0005-0.0018 (FineMath most). That's the same 0.001 as at 45 minutes, so this gain, unlike free value residual's,
  holds at the longer run, but it's a third of the seed spread at 3 hours (0.0034 between 28b and 30d) and a tenth of
  the margin. Together with free value residual (0.0014 against its paired run, 34a) it makes two consistent
  0.001-size gains: worth bundling into a fourth base, and confirming with a second seed first, but no reason to train
  one on their own.

| Run | Weighted | FineWeb-Edu | FineMath | ClimbMix | python-edu | Wiki | Tokens | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 36f baseline | 1.1043 | 1.1475 | 1.0036 | 1.0668 | 0.8163 | 1.3994 | 369M | 34.2k |
| 36g NorMuon | **1.1033** | 1.1469 | 1.0018 | 1.0662 | 0.8147 | 1.3987 | 368M | 34.0k |

## Warmdown test: TinyGSM, a gentler decay, a shorter warmdown (37)

The first use of the warmdown test (RESEARCH.md, measurement 3). One 3-hour trunk (16×640, tokenizer v2, mix 23a,
the mid-training recipe, `compile_loss`) trained to 60% of its budget and saved there (step 11,007, 219M tokens); five
endings continued from that file, so they differ only in how they end (same data order up to 80%, no seed noise
between them):

- **A** current: linear decay to 0 over the last 40%; the last 20% at 1024 context with 35% midtrain24.
- **B** A with the LR floor at a third of the peak (`min_lr_frac=0.33`, Luo et al. 2025's moderate decay) and the
  evaluated weights an EMA (0.999) over the warmdown.
- **C** A with 25% TinyGSM in the last 20% (`tinygsm13`: 193k problems of shard 13, used by no SFT or RL set; 25M
  tokens), taken from the web sources; midtrain24 stays at 35%.
- **D** C with B's floor and EMA.
- **E** A with a 20% warmdown: constant LR until 80%, then linear decay to 0, so the decay and the mid-training mix
  start together.

BPB (lower is better; GSM8K solutions, MBPP and docstrings from targetval.py), then the 1024-context downstream check
(the same short SFT for every ending, greedy GSM8K and SVAMP with the Python tool, SQuAD reading on 3,000 items):

| Ending | Weighted | Wiki | Mid-training val | GSM8K solutions | MBPP | Chat val loss | GSM8K | SVAMP | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A current | **1.1131** | 1.3829 | 0.7153 | 0.9233 | 0.8846 | 1.9774 | 5.5% | 18.5% | 39.6% |
| B floor ⅓ + EMA | 1.1239 | 1.4070 | 0.7711 | 0.9507 | 0.8854 | 2.0042 | 5.3% | 18.1% | 38.5% |
| C + TinyGSM | 1.1214 | 1.3876 | 0.7140 | **0.9005** | 0.8901 | 1.9785 | 7.4% | **22.6%** | 38.9% |
| D C + floor ⅓ + EMA | 1.1279 | 1.4085 | 0.7671 | 0.9260 | 0.8858 | 2.0031 | **7.7%** | 21.3% | 38.7% |
| E 20% warmdown | 1.1133 | **1.3783** | **0.6970** | 0.9075 | **0.8818** | **1.9291** | 7.6% | 20.0% | **40.4%** |

Standard errors: about 0.6-0.7 points for GSM8K at these rates, 1.2-1.3 for SVAMP, 0.9 for reading, so differences
of 2 points on GSM8K or 4 on SVAMP are about 2-2.5 standard errors (single trunk, single seed).

- **The gentle decay loses at this scale.** B is worse than A on everything, including the targeted text it's meant
  to protect (GSM8K solutions +0.027, mid-training val +0.056, chat loss +0.027), and D gives back most of C's BPB
  gain; downstream math is level (B vs A, D vs C within noise). B and D change two things, the floor and the EMA, so
  which one costs isn't separated; the likely one is the floor: with 72 minutes of warmdown, ending at a third of the
  peak leaves the weights noisier than a decay to zero, which a 0.999 EMA (about the last thousand steps) doesn't
  undo. Luo et al.'s gains were 0.4-0.6 benchmark points at 1.5B and 30B tokens with a quality curriculum; not
  adopted here.
- **A 20% warmdown is free on general BPB and better on everything task-like.** E ties A on weighted BPB (+0.0002)
  and is better on Wikipedia (-0.005), mid-training val (-0.018), GSM8K solutions (-0.016) and MBPP, and after the
  short SFT its chat loss is 0.048 lower (the largest chat difference between any two bases so far), GSM8K +2.1,
  SVAMP +1.5, reading +0.8. Two things change together: more time at the peak LR, and the mid-training data meeting
  the whole decay instead of its second half.
- **TinyGSM in the warmdown works.** C is 0.023 better on GSM8K solutions for 0.008 on weighted BPB (it displaces a
  quarter of the web tokens), and after the short SFT GSM8K +2.0 and SVAMP +4.1, the largest SVAMP gain of any base
  change; reading is level (-0.7) and chat unchanged.
- **Next:** C's mix on E's schedule, the obvious combination, is untested; it can branch from the same trunk. If the
  gains add, a fourth base would use both, with more TinyGSM (5 shards unused by SFT) sized for 24 hours.

## Warmdown test, replicated: TinyGSM on a 20% warmdown (38)

Overnight after 37: **F**, C's mix (25% TinyGSM in the last 20%) on E's schedule (20% warmdown), from 37's trunk; then
a second trunk on seed 1338 (same recipe, saved at 60%) with endings A, E and F, to check 37 on new data order and
initialization. Same evaluations as 37. Peer sessions held a steady CPU load of about 3 throughout, as in 37.

| Ending | Seed | Weighted | Mid-training val | GSM8K solutions | Chat val loss | GSM8K | SVAMP | Reading |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A current | 1337 / 1338 | 1.1131 / 1.1130 | 0.7153 / 0.7146 | 0.9233 / 0.9217 | 1.977 / 1.975 | 5.5% / 6.1% | 18.5% / 19.4% | 39.6% / 39.0% |
| E 20% warmdown | 1337 / 1338 | 1.1133 / 1.1135 | 0.6970 / 0.6962 | 0.9075 / 0.9033 | 1.929 / 1.927 | 7.6% / 7.6% | 20.0% / 20.4% | 40.4% / 39.3% |
| C + TinyGSM | 1337 | 1.1214 | 0.7140 | 0.9005 | 1.979 | 7.4% | 22.6% | 38.9% |
| **F TinyGSM + 20% warmdown** | 1337 / 1338 | 1.1246 / 1.1245 | 0.6962 / 0.6954 | **0.8804 / 0.8776** | **1.931 / 1.930** | **10.3% / 10.1%** | **25.8% / 27.4%** | 40.3% / 39.8% |

- **37 replicates.** On the second trunk, E again ties A on general BPB (+0.0005), lowers chat loss by 0.049 (0.048
  on the first) and gains on GSM8K solutions (-0.018), GSM8K (+1.5) and SVAMP (+1.0).
- **The two changes add, and more than add on math.** F gains GSM8K +4.8 / +4.0 and SVAMP +7.3 / +8.0 over A on the two
  trunks, against +2.0 / +4.1 for TinyGSM alone and +2.1 / +1.5 for the shorter warmdown alone (seed 1337). It keeps
  E's chat loss and reading. With a 20% warmdown the TinyGSM data arrives at the peak LR and gets the whole decay.
- **The cost:** general BPB +0.0115 on both seeds, from the quarter of the last 20%'s web tokens TinyGSM displaces
  (C alone: +0.008); Wikipedia +0.002, so it's web text the model sees less of, not knowledge lost. That's above
  the 0.01 speedrun margin, but the model's purpose is chat and math, as with mid-training's accepted 0.007 (32).
- **For a fourth base:** a 20% warmdown with TinyGSM in it. At 24 hours the last 20% is about 600M tokens, so 25% is
  about 150M tokens of TinyGSM, about a million problems, which shards 13-16 (unused by any SFT) hold several times
  over. Whether more than 25% pays, or TinyGSM before the decay, are the next questions for this test.

## Warmdown test: more TinyGSM, or TinyGSM earlier (39)

Two follow-ups to F (25% TinyGSM in a 20% warmdown, 38), from 37's seed-1337 trunk, both on the 20% warmdown and
drawing from `tinygsm13all` (all of shard 13: 673k problems, 88M tokens; F used its first 25M):

- **G** 40% TinyGSM in the last 20% (midtrain24 35%, web 25%).
- **H** TinyGSM from 60%: 15% during 60-80%, at the constant peak LR, then F's mix (25%) for the last 20%.

G and H see about the same number of TinyGSM tokens (about 29M; F about 18M); H spreads them over twice as long and
starts them at the peak LR.

| Ending | Weighted BPB | Wiki | Mid-training val | GSM8K solutions | MBPP | Chat val loss | GSM8K | SVAMP | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A current (37) | **1.1131** | 1.3829 | 0.7153 | 0.9233 | **0.8846** | 1.977 | 5.5% | 18.5% | 39.6% |
| E 20% warmdown (37) | 1.1133 | **1.3783** | 0.6970 | 0.9075 | 0.8818 | **1.929** | 7.6% | 20.0% | 40.4% |
| F 25% TinyGSM, last 20% (38) | 1.1246 | 1.3846 | **0.6962** | 0.8804 | 0.8859 | 1.931 | 10.3% | 25.8% | 40.3% |
| G 40% TinyGSM, last 20% | 1.1361 | 1.3896 | 0.6957 | **0.8641** | 0.9022 | 1.934 | 12.4% | 26.6% | 40.2% |
| H 15% from 60%, then 25% | 1.1266 | 1.3865 | 0.6972 | 0.8706 | 0.8911 | 1.933 | **14.9%** | **30.5%** | **40.5%** |

- **Earlier beats more.** With the same TinyGSM tokens, H gains GSM8K +2.5 and SVAMP +3.9 over G for a third of G's
  BPB cost (+0.002 over F against +0.0115). Against F, H is GSM8K +4.6 (about 5 standard errors) and SVAMP +4.7, for
  0.002 BPB. Chat loss and reading are level across F, G and H.
- **More in the decay alone gives less per token:** G's 11M extra TinyGSM tokens over F buy GSM8K +2.1 and SVAMP +0.8
  for 0.0115 BPB; it also loses MBPP BPB (0.9022 against 0.8859), the code the displaced python-edu tokens taught.
- So the trend from 37 continues: TinyGSM at the peak LR, followed by the decay, is where it pays. The warmdown test
  can't vary anything before 60% (that's the trunk), so how much earlier and how much more is for full 3-hour runs.
  One trunk and one seed for G and H (F and the 20% warmdown replicated on a second trunk, 38).

## When should TinyGSM start? Full 3-hour runs, two seeds (40)

H (39) put TinyGSM in at 60%, at the constant peak LR, the earliest the warmdown test can reach. Full 3-hour runs
test earlier starts, each with H's total of about 29M TinyGSM tokens (from `tinygsm13all`) and the same last 20%
(20% warmdown, 25% TinyGSM, 35% midtrain24):

- **40a** 3.75% TinyGSM from the start.
- **40b** 7.5% from 40% (identical to H's trunk up to 40%: same seed, same source order).

Then H on 38's seed-1338 trunk and 40a as a full seed-1338 run, for second seeds. CPU load varied from 3 to 7 across
these runs (peer sessions at nice 10-19) without moving throughput (33.4-33.8k tok/s, 361-365M tokens).

| Run | TinyGSM before 80% | Seed | Weighted | GSM8K solutions | MBPP | Chat val loss | GSM8K | SVAMP | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A current (37/38) | none, 40% warmdown | 1337 / 1338 | 1.1131 / 1.1130 | 0.9233 / 0.9217 | 0.8846 / 0.8741 | 1.977 / 1.975 | 5.5% / 6.1% | 18.5% / 19.4% | 39.6% / 39.0% |
| F (38) | none | 1337 / 1338 | 1.1246 / 1.1245 | 0.8804 / 0.8776 | 0.8859 / 0.8850 | 1.931 / 1.930 | 10.3% / 10.1% | 25.8% / 27.4% | 40.3% / 39.8% |
| H (39) | 15% from 60% | 1337 / 1338 | 1.1266 / 1.1268 | 0.8706 / 0.8702 | 0.8911 / 0.8825 | 1.933 / 1.933 | **14.9% / 14.6%** | 30.5% / 30.3% | 40.5% / 39.9% |
| 40a | 3.75% from the start | 1337 / 1338 | 1.1246 / 1.1247 | 0.8748 / 0.8676 | 0.8903 / 0.8769 | **1.928 / 1.928** | 13.7% / 13.7% | 31.0% / 28.3% | 40.2% / 39.9% |
| 40b | 7.5% from 40% | 1337 | 1.1257 | 0.8700 | 0.8876 | 1.931 | 14.4% | 29.8% | 38.7% |

- **H replicates:** 14.6% / 30.3% on the second seed against 14.9% / 30.5%. Over two seeds, TinyGSM before the decay
  (H, 40a) gives GSM8K 13.7-14.9% against 10.1-10.3% for the same tokens' worth of the decay-only F and 5.5-6.1% for
  the current recipe.
- **When it starts hardly matters, as long as it's before the decay.** Averaged over two seeds, H (from 60%) is
  14.75% / 30.4% and 40a (throughout) 13.7% / 29.65%: H is ahead by 1.05 GSM8K points, about 1.2 standard errors of
  the difference, while 40a is 0.002 better on general BPB and 0.005 on chat loss. 40b sits between them.
- **For a fourth base:** either schedule; H's (15% from 60%, then 25% in a 20% warmdown) has the slight math edge and
  puts all TinyGSM in the last 40%, which keeps the first 60% identical to a plain run (useful for saved trunks).
  At 24 hours that's about 90M + 150M tokens of TinyGSM, about 1.6M problems: shards 13-16 hold about 2.7M.

## NorMuon and free value residual on the new recipe (41)

Both changes gained about 0.001 BPB alone (NorMuon 35-36, free value residual 33-34), under the 0.01 margin. Tested
together on H's recipe (TinyGSM 15% from 60%, then 25% in a 20% warmdown), full 3-hour runs on seeds 1337 and 1338,
each against H on the same seed (same initialization and data order):

| Run | Seed | Weighted | FineWeb-Edu | FineMath | Wiki | GSM8K solutions | Chat val loss | GSM8K | SVAMP | Reading | Tokens | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H (39) | 1337 | 1.1266 | 1.1682 | 1.0296 | 1.3865 | 0.8706 | 1.933 | 14.9% | 30.5% | 40.5% | 363M | 33.6k |
| H + NorMuon + free VR | 1337 | **1.1239** | 1.1656 | 1.0267 | 1.3842 | 0.8677 | 1.931 | 15.3% | 29.0% | 40.1% | 356M | 33.0k |
| H (39) | 1338 | 1.1268 | 1.1683 | 1.0300 | 1.3871 | 0.8702 | 1.933 | 14.6% | 30.3% | 39.9% | 364M | 33.7k |
| H + NorMuon + free VR | 1338 | **1.1238** | 1.1654 | 1.0266 | 1.3852 | 0.8623 | 1.925 | 14.6% | 30.7% | 38.7% | 358M | 33.1k |

- **The BPB gain adds up and replicates:** -0.0027 and -0.0030, on every source, with 1.7% fewer tokens (NorMuon's
  per-step cost). About the sum of the two single gains, and the same-seed pairs agree to 0.0003, so it's real,
  though under a third of the speedrun margin.
- **Downstream it's a tie:** GSM8K +0.4 / 0.0, SVAMP -1.5 / +0.4, reading -0.4 / -1.2, chat loss -0.002 / -0.008,
  all within noise.
- Kept for the fourth base, since it's consistent and costs nothing downstream; it would be dropped if it ever
  complicated anything (resuming from older checkpoints, for example).

## The fourth base (`long-640-v4`)

16×640 for 24 hours (startup counted), long-640's recipe with the changes from 35-41: `compile_loss`, NorMuon and
free value residual, a 20% warmdown, and TinyGSM (shards 13-14, 1.34M problems, 180M tokens, used by no SFT or RL set)
at 15% from 60% and 25% in the last 20%, beside midtrain24's 35%. One attempt, no restarts; 109,215 steps, 2,877M
tokens at 33.3k tok/s (long-640: 34.0k; NorMuon costs about 1.5%).

| Base | Weighted | FineWeb-Edu | FineMath | ClimbMix | python-edu | Wiki | GSM8K solutions | MBPP | HellaSwag | PIQA | ARC-e | ARC-c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long-640 (third model) | **1.0161** | **1.0632** | **0.9062** | **0.9887** | **0.7321** | | 0.8097 | 0.7905 | 31.4 | 62.1 | 46.2 | 24.5 |
| long-640-v4 | 1.0299 | 1.0761 | 0.9220 | 1.0011 | 0.7500 | 1.2843 | **0.7460** | **0.7901** | 31.4 | 61.9 | 45.4 | 24.2 |

(Benchmarks are acc_norm.) As at 3 hours: general BPB 0.014 worse, since TinyGSM displaces a fifth of the last 40%'s
web tokens, GSM8K-solution BPB 0.064 better, MBPP level, and the multiple-choice benchmarks within a standard error.

### The fourth model (`rl-vote-read-r1-v4`)

The third model's post-training (README, "The current model, end to end"), unchanged, on long-640-v4; stages after
the combined SFT run by `training_runs/post-v4.sh`. Every stage scores above the third model's at the same point:

| Stage | Third model: GSM8K / SVAMP | Fourth model: GSM8K / SVAMP |
|---|---:|---:|
| Combined SFT (sft-v3 / sft-v4) | 34.7 / 54.0% | **39.5 / 56.5%** |
| Reading SFT | 31.1 / 53.7% | **36.7 / 56.5%** |
| Abstention SFT | 34.0 / 54.8% | **37.8 / 56.7%** |
| Math RL, 150 steps | 38.4 / 57.7% | **41.9 / 59.2%** |
| Vote SFT and math RL, 100 steps (posteval) | 39.7 / 56.6% | **44.1 / 59.0%** |

The full evaluation (`posteval.py --val_data=sft-v3`), rl-vote-read-r1-v3 against rl-vote-read-r1-v4:

| | v3 | v4 |
|---|---:|---:|
| Chat val loss | 1.5958 | **1.5785** |
| GSM8K / SVAMP | 39.7 / 56.6% | **44.1 / 59.0%** |
| TriviaQA correct / abstain / wrong (score) | 10.2 / 85.3 / **4.5%** (+0.058) | **12.5** / 81.2 / 6.3% (**+0.062**) |
| NQ correct / wrong (score) | 1.8 / **2.1%** (**-0.003**) | **2.2** / 3.5% (-0.013) |
| SQuAD reading correct / wrong | **11.6** / 5.7% | 11.0 / 5.6% |
| Retrieved reading correct / wrong | 10.5 / **2.4%** | **12.9** / 3.4% |
| HumanEval / MBPP pass@1 | 5.5 / 4.4% | **6.1 / 5.0%** |
| HellaSwag / PIQA / ARC-e / ARC-c | 29.1 / 60.5 / 42.9 / 20.6 | 29.0 / 60.1 / 43.1 / 20.1 |

GSM8K is 4.4 points better (2.3 standard errors) and SVAMP 2.4: the 3-hour tests (39-41) predicted the direction, and
the gain shrinks from about 9 points after the short SFT to 4-5 after full post-training, which trains on 12 TinyGSM
shards. The model answers more factual questions, rightly and wrongly (TriviaQA precision 66% against 69%), with the
score level. Post-training took 19.5 h against 20.7 h: the relabel 1.5 h (2.5 h for the third model, slowed then by
another job's CPU load) and the first RL 0.7 h (1.1 h).

Driver 621.47 (installed on 2026-12-09, during the combined SFT) wedged the SFT's GPU context inside a kernel launch
four times in two hours (the stack, from `sft.py`'s new USR1 handler, ends in Triton's launcher; the GPU idles while
the process spins in kernel time, and a fresh process uses the GPU normally), then not again in the 9 h after. Each
restart resumes from the last checkpoint, whose training time is what budget.py counts, so the lost work isn't charged;
post-v4.sh checkpoints SFT every 5 minutes, kills a run 5 minutes after its last heartbeat, and watches the labelling
jobs through an optional heartbeat in `chat.generate` (`HEARTBEAT_FILE`).

**Test-time majority vote** (`chat.py --pass_k=16 --temperature=1.0`, as for rl-abstain-v3 above): GSM8K maj@16
**49.9%** (maj@8 48.5%, pass@16 71.3%), SVAMP 62.3% (pass@16 82.7%), against 44.1 / 59.0% greedy; the third
model's earlier vote reached 46.8 / 58.7%. A single T=1.0 sample is again below greedy (38.7 / 54.8%).

**Half the SFT's TinyGSM** (`training_runs/night-t6.sh`): the base saw TinyGSM in pretraining and its lead shrinks
through post-training, so the combined SFT with 6 TinyGSM shards instead of 12 (sft-t6, everything else as sft-v3:
742k rows against 1,325k), then the same post-training:

| Stage | Full SFT: GSM8K / SVAMP | Half the TinyGSM: GSM8K / SVAMP |
|---|---:|---:|
| Combined SFT | **39.5 / 56.5%** | 34.7 / 51.9% |
| Reading SFT | **36.7 / 56.5%** | 31.9 / 51.7% |
| Abstention SFT | **37.8 / 56.7%** | 32.8 / 52.4% |
| Math RL, 150 steps | **41.9 / 59.2%** | 38.4 / 55.8% |
| Final (posteval) | **44.1 / 59.0%** | 41.3 / 53.9% |

TriviaQA score +0.067 (12.1% correct, 5.5% wrong) against +0.062, code and multiple choice level, chat val loss 1.544
against 1.579, in 12.8 h against 19.5 h. Math loses 2.8 GSM8K points (about 1.4 standard errors) and 5.1 on SVAMP
(2.3), and RL narrows but doesn't close the gap. Pretraining TinyGSM replaces part of the SFT's, not all of it: with 6
shards this base is level with the third model's 12 on GSM8K (34.7% for both after the combined SFT, 41.3 against
39.7% at the end) but behind on SVAMP (53.9 against 56.6%). The 6.7 h saved would have to buy more than the loss; the
full recipe stays.

**More of the SFT's TinyGSM** (`training_runs/night-t15.sh`): 15 shards (0-11, 13, which the base saw in
pretraining, and the unused 15-16) instead of 12, 1,698k rows against 1,325k, to spend the 4.5 h the budget had
left. `prepare_sft.py` now encodes into flat arrays (the per-conversation arrays' overhead ran the 12-shard build out
of memory; output byte-identical), so the build fits in about 10 GB.

| Stage | 6 shards | 12 shards (current) | 15 shards |
|---|---:|---:|---:|
| Combined SFT | 34.7 / 51.9% | 39.5 / 56.5% | **40.3 / 57.4%** |
| Reading SFT | 31.9 / 51.7% | 36.7 / 56.5% | **37.4 / 57.4%** |
| Abstention SFT | 32.8 / 52.4% | 37.8 / 56.7% | **38.2 / 57.2%** |
| Math RL, 150 steps | 38.4 / 55.8% | 41.9 / **59.2%** | **43.6** / 57.0% |
| Final (posteval) | 41.3 / 53.9% | **44.1 / 59.0%** | 43.4 / 58.0% |
| Post-training time | 12.8 h | 19.5 h | 24.3 h |

The SFT gain flattens: 6 to 12 shards added 4.8 GSM8K points after the combined SFT, 12 to 15 adds 0.8, and after
the rest of post-training the 15-shard model is level with the 12-shard one (GSM8K 43.4 against 44.1%, SVAMP 58.0
against 59.0%, both within a standard error; TriviaQA +0.060, code and multiple choice level). It also ran 0.3 h over
the 24 h budget: the 18.4 h SFT as estimated, and the labelling and RL stages 0.9 h slower than the fourth model's
under other sessions' CPU load (relabel 1.75 h against 1.48 h). The fourth model stays; at 84M parameters, more
TinyGSM in SFT doesn't move the final math score past 12 shards. Driver 621.47 hung the SFT five times in 18 h
(the same Triton launch), each caught within 5 minutes and resumed from a 5-minute checkpoint.

## Target-text validation BPB (`targetval.py`)

BPB on text like what the model must produce after post-training, scored beside the general sets for 24 base
checkpoints (the 22 with downstream results and both 24-hour runs), each tokenized with the model's own tokenizer:
GSM8K's training solutions in plain text (`gsm8k-train`, 1.2M tokens), MBPP's training problems with solution and tests
(`mbpp-train`, 63k), and functions with docstrings from python-edu's val split (`py-docstring`, 340k). None are in
pretraining data, and none are the test sets we report.

| | FineWeb-Edu | FineMath | python-edu | gsm8k-train | mbpp-train | py-docstring |
|---|---:|---:|---:|---:|---:|---:|
| 30b-ctx1024 (16×640, 3 h) | 1.1493 | 1.0055 | 0.8182 | 0.9913 | 0.8681 | 0.8140 |
| 32a-midtrain (the same with mid-training) | 1.1547 | 1.0158 | 0.8291 | **0.9439** | 0.8821 | 0.8245 |
| long-704 (second model's base, almost no code) | 1.0254 | 0.8868 | 1.2420 | 0.8829 | 1.3898 | 1.2461 |
| long-640 (third model's base, mid-trained) | 1.0632 | 0.9062 | 0.7321 | **0.8097** | 0.7905 | 0.7362 |

- **Within a data recipe the target sets repeat the nearest general set.** Across all 24 checkpoints `gsm8k-train`
  correlates 0.97 with FineMath (and sits 0.00-0.02 below it), `mbpp-train` 0.994 and `py-docstring` 0.9997 with
  python-edu. Over the 19 runs with a 512-context downstream SFT, each target set's correlation with GSM8K, SVAMP and
  reading after SFT matches its general twin's to within 0.02, raw and after removing what FineWeb-Edu BPB explains.
- **They separate where the backlog expected: mid-training.** 32a-midtrain is 0.005-0.011 worse than 30b-ctx1024 on
  every general set but 0.047 better on `gsm8k-train`, and its downstream run agreed with the target set (GSM8K 4.6
  vs 3.8%, reading 40.6 vs 36.6%). long-640 is 0.097 below its FineMath BPB on `gsm8k-train` where every non-mid-trained
  model is 0.00-0.02 below. Part of this is closeness rather than skill: the mid-training mix holds TinyGSM, synthetic
  problems in GSM8K's style, though in chat format with Python solutions rather than GSM8K's prose.
- The code sets add nothing over python-edu BPB, since no recipe here has targeted code data.
- After removing FineWeb-Edu BPB, the code-like sets keep a partial correlation of about -0.45 with downstream GSM8K
  and SVAMP (lower BPB, higher score; FineMath and `gsm8k-train` about -0.3), in line with python-edu helping the
  math tool. With 19 runs, that's at the edge of noise.
- Use: `gsm8k-train` beside the score whenever a recipe changes the data near the end of training (mid-training,
  warmdown mixes, Research item 3); for other changes the general per-source numbers already say the same.

## Notes

- **20a-c (data comparison):** each run is scored on the same FineWeb-Edu / FineMath val text as before, which favors
  mixes that train on FineWeb-Edu, so benchmarks decide. Val BPB on the candidates' own val sets, and benchmarks:

  | | ClimbMix | Cosmopedia | python-edu | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | Mean |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 19a | 1.1857 | 1.0463 | 1.5167 | 26.95 | 56.75 | 41.62 | 18.60 | 35.98 |
  | 20a ClimbMix | 1.1300 | 0.9562 | 1.4104 | 26.94 | 61.10 | 43.06 | 18.60 | 37.42 |
  | 20a seed 1338 | 1.1361 | 0.9645 | 1.4132 | 27.24 | 59.47 | 44.57 | 18.86 | 37.53 |
  | 20b Cosmopedia | 1.1775 | 0.8163 | 1.4120 | 26.98 | 59.30 | 41.04 | 16.89 | 36.05 |
  | 20c python-edu | 1.1949 | 1.0536 | 0.9291 | 26.76 | 57.34 | 41.54 | 18.94 | 36.14 |

  ClimbMix's gain holds on a second seed: about +1.5 points of benchmark mean (PIQA +2.7 to +4.4, ARC-Easy +1.4 to
  +3.0, standard errors about 1.1 and 1.0), and better BPB on every val set except FineWeb-Edu's. Python files take
  python-edu BPB from 1.52 to 0.93 for 0.01 of the score, so code is cheap to add. Cosmopedia helps only its own val
  set. Our tokenizer was trained without code: 2.99 bytes per token on python-edu vs 4.42 on FineWeb-Edu.
- **Measurement round (22):** the same checkpoints rescored with length-corrected multiple choice (`acc_norm`, per
  byte; `acc_pmi`, relative to the option after just "Answer:") and BPB on a Wikipedia set from none of the mixes
  (every 1,000th DPR passage, 3.4M tokens); then the downstream check (downstream.py) on three bases: a 548-step SFT
  at 512 context on 100k TinyGSM solutions, the SQuAD reading demos that fit and 5k chat conversations, then GSM8K
  and SVAMP with the Python tool and the SQuAD reading check (1,417 items).

  | | Wikipedia BPB | Benchmarks: accuracy / acc_norm / acc_pmi mean | GSM8K | SVAMP | Reading | Chat val loss |
  |---|---:|---:|---:|---:|---:|---:|
  | long-704 (24 h) | 1.2744 | 40.77 / 40.53 / 40.27 | | | | |
  | 19a | 1.4594 | 35.98 / 36.16 / 36.14 | 0.8% | 7.7% | 19.1% | 2.468 |
  | 20a ClimbMix | 1.5268 | 37.42 / 37.81 / 38.02 | 1.1% | 7.1% | 17.8% | 2.402 |
  | 20a seed 1338 | 1.5321 | 37.53 / 37.57 / 38.19 | | | | |
  | 20b Cosmopedia | 1.4697 | 36.05 / 36.29 / 36.78 | | | | |
  | 20c python-edu | 1.4718 | 36.14 / 35.99 / 36.64 | 1.6% | 8.6% | 22.9% | 2.406 |
  | 21a recurrent | 1.4736 | 35.84 / 35.57 / 36.23 | | | | |
  | 21b hybrid | 1.4676 | 35.84 / 35.62 / 36.51 | | | | |

  Standard errors: GSM8K about 0.3, SVAMP 0.8-0.9, reading 1.0-1.1 points (sampling only; one SFT per base).
  - Length correction moves ARC-Challenge from below chance (17-19%) to about chance (21-24% `acc_norm`), but the
    ranking of the runs is the same under all three scores: ClimbMix is +1.4 to +1.9 points on both seeds.
  - The Wikipedia set isn't neutral: it favors FineWeb-Edu, whose educational web text is closest to encyclopedia
    prose. ClimbMix, which drops FineWeb-Edu, is 0.07 worse there. So no single BPB set judges mixes, and the
    downstream check has to.
  - Downstream, ClimbMix's benchmark gain doesn't carry over to math or reading (SVAMP -0.6, reading -1.3, both
    within about one standard error), though it gives the lowest chat loss. Python files give the best math and
    reading of the three: reading +3.8 points (about 2.5 standard errors), SVAMP +0.9, GSM8K +0.8, and chat loss
    as good as ClimbMix's. Code helping reading fits it being text where exact lookup of earlier content pays.
  - The first downstream attempt hung for 3.5 hours: the Python tool's multiprocessing workers re-imported the main
    script (torch, fla) for about 7 s each, past the tool's timeout. The tool is now a small server process.
- **Mix round 2 and noise (23-24):** downstream checks on second base seeds, and three more mixes (45-minute
  speedruns, all scored as in the measurement round).

  | Base (training mix) | Benchmarks acc_norm mean | GSM8K | SVAMP | Reading | Chat val loss |
  |---|---:|---:|---:|---:|---:|
  | 19a (FineWeb-Edu 70, FineMath 30) | 36.16 | 0.8% | 7.7% | 19.1% | 2.468 |
  | 20a ClimbMix 70, FineMath 30 | 37.81 | 1.1% | 7.1% | 17.8% | 2.402 |
  | 20a seed 1338 | 37.57 | 1.3% | 6.7% | 15.7% | 2.417 |
  | 20c FineWeb-Edu 60, FineMath 25, python-edu 15 | 35.99 | 1.6% | 8.6% | 22.9% | 2.406 |
  | 20c seed 1338 | 35.25 | 1.6% | 8.9% | 14.8% | 2.418 |
  | 20e FineWeb-Edu 45, FineMath 25, python-edu 30 | 35.48 | 1.7% | 8.6% | 18.1% | 2.430 |
  | 23a FineWeb-Edu 30, ClimbMix 30, FineMath 25, python-edu 15 | 36.56 | 2.1% | 8.7% | 17.6% | 2.362 |
  | 23b FineWeb-Edu 35, ClimbMix 35, FineMath 15, python-edu 15 | 36.23 | 1.1% | 7.6% | 22.1% | 2.363 |

  - The reading check after a short SFT is dominated by base-seed noise: the same mix on two seeds gives 22.9% and
    14.8% (python-edu) or 17.8% and 15.7% (ClimbMix). 20c's reading gain was noise. Reading can't rank mixes at this
    scale without several seeds.
  - SVAMP is steadier and shows code helping: 8.6-8.9% for the four mixes with python-edu and FineMath 25, against
    6.7-7.7% without it. GSM8K is below 2.2% everywhere, too low to separate anything.
  - ClimbMix's benchmark gain holds (+1.4 to +1.7 points on two seeds) and ClimbMix mixes give the lowest chat loss.
    Python-edu costs a little on benchmarks (0.2-0.9 points).
  - 23a, the combined mix, is the best all-round: lowest chat loss with 23b, the best GSM8K and SVAMP, benchmarks
    between the two parents, and python-edu BPB 0.93 (19a: 1.52). FineMath at 15% (23b) is worse at math (SVAMP
    7.6%, GSM8K 1.1%) than at 25%.

- **Question order (24):** SQuAD reading with the passages and question in the user message: the question before the
  passages, after them, or both. Each base gets the same reading SFT (42,752 items that fit at 512 in every order,
  plus 5k chat conversations) for each order, scored on the same 3,000 validation items (standard error about 0.7).

  | | Question first | Question last | Both |
  |---|---:|---:|---:|
  | 19a attention | 15.8% | 25.5% | 25.6% |
  | 21a recurrent | 8.9% | 17.2% | 16.4% |
  | 21b hybrid (2 of 12 attention) | 11.9% | 14.9% | 15.0% |
  | 21c Gated DeltaNet | 9.8% | 15.7% | 16.7% |

  - The expected recurrent effect, that knowing the question first helps an RNN decide what to keep, doesn't show at
    this scale. Every architecture does much better with the question right before the answer, attention included
    (+9.7 points), and asking it twice adds nothing over asking it last. These models find answers by matching the
    question against the passages close to where they answer, not by carrying it through 400 tokens.
  - The attention-recurrent gap stays at 8-10 points whatever the order, so it isn't an ordering problem.
  - For the main model: the search format puts the question before the results. Restating the question after the
    results, just before the answer, is a cheap change that this suggests could lift reading by several points.
  - Gated DeltaNet at 158M tokens (85 min, 31.0k tok/s): weighted BPB 1.1956, between the simple recurrence (1.2022)
    and the hybrid (1.1864); 10.6% on the earlier reading check. Recurrent models are slower than attention here
    (31-40k tok/s vs 58k) and behind at equal tokens, so under the project's fixed time budgets they aren't
    candidates for the next model.
- **Restated question (25):** the question-order test suggested putting the question right before the answer. Two
  short SFTs from rl-abstain on the same 60k search replies (40k SQuAD reading, 20k relabelled TriviaQA/NQ, with 5k
  chat and 20k TinyGSM replay; lr 1e-4), as they are or with the model writing `Question: <question>` after the
  results and before `####` (9% more rows, 620 steps vs 566).

  | | Reading, handed paragraph: correct / abstain / wrong | Reading, real BM25 results | TriviaQA: correct / abstain / wrong | NQ score |
  |---|---:|---:|---:|---:|
  | rl-abstain | 23.8 / 55.2 / 21.1% | 8.7 / 87.2 / 4.1% | 7.5 / 84.7 / 7.8% | -0.027 |
  | plain SFT | 40.2 / 7.0 / 52.8% | 6.1 / 88.8 / 5.2% | 6.4 / 87.3 / 6.4% | -0.032 |
  | restated SFT | 39.2 / 6.5 / 54.3% | 6.0 / 80.7 / 13.4% | 6.2 / 79.0 / 14.9% | -0.045 |

  No gain: correct answers are unchanged within error, and the restated model abstains less and answers wrongly more
  often (TriviaQA wrong 6.4% -> 14.9%). The main format already has the question just before the results in the
  search call, and in the question-order test the gain came from where the question sits in the prompt, not from the
  model copying it out. Dropped.
- **Mid-training (32):** 32a is 30b (16×640, 3 hours, 1024 context for the last 20%) with 35% of the last 20% on a
  task-like source in the chat format, trained on whole: TinyGSM solutions (problems 100k-250k of shard 0, which the
  downstream SFT doesn't use), all SQuAD reading demonstrations (the same ones the downstream SFT uses) and
  smol-smoltalk groups 5-35 (the SFT uses 0-5); 84.7M tokens, about a third of them seen. The other 65% keeps mix 23a's
  proportions. The downstream check here is a 1024-context SFT (63M tokens instead of 32M at 512, since longer reading
  conversations fit; 3,000 reading items), so its numbers compare only with each other.

  | | Weighted BPB | Wikipedia | acc_norm mean | Chat val loss | GSM8K | SVAMP | Reading |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 30d (512 throughout) | **1.1007** | 1.3962 | 38.93 | 2.067 | 4.1% | 13.0% | 35.7% |
  | 30b (1024 for the last 20%) | 1.1061 | 1.4021 | 38.38 | 2.074 | 3.8% | 13.8% | 36.6% |
  | 32a (1024 and task data) | 1.1131 | **1.3700** | 38.33 | **2.025** | **4.6%** | **14.1%** | **40.6%** |

  Standard errors: GSM8K 0.55, SVAMP 1.1, reading 0.9 points. 1024 context alone buys nothing after a 1024-context
  SFT. The task data costs 0.007 BPB on web text (it replaces a third of the warmdown's web tokens) and gains 0.04-0.05
  chat loss, beyond the 0.011 between base seeds, and 4-5 points of reading; GSM8K and SVAMP are up within error.
  Wikipedia BPB improves because SQuAD's passages are Wikipedia. The reading gain is partly a second pass over the SFT's
  own demonstrations, and the chat gain comes from 30,000 more conversations, so what it shows is that task data is
  worth more than the same pretraining time on web text; whether it beats putting that data in post-training instead
  isn't tested. The third model's pretraining ends with this stage.
- **Base options at 16×640 (30-31):** 3 hours each like 28b, with a second seed of 28b for the noise level. Untied
  embeddings get their own AdamW LRs (`embed_lr`, `head_lr`; Muon matrices unchanged); 30b trains at 1024 context
  for the last 20% (same tokens per micro-batch). BPB is still scored at 512.

  | | Weighted BPB | python-edu | Wikipedia | acc_norm mean | Chat val loss | GSM8K | SVAMP | Reading |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 28b (seed 1337) | 1.1041 | 0.8152 | 1.3987 | 38.42 | 2.128 | 2.4% | 13.3% | 21.3% |
  | 30d (seed 1338) | **1.1007** | **0.8114** | **1.3962** | 38.93 | **2.117** | 2.9% | 11.2% | 22.2% |
  | 30a untied, embed 1e-2, head 1e-3 | 1.1039 | 0.8175 | 1.3988 | 38.41 | 2.137 | 1.8% | 10.5% | 20.5% |
  | 30c untied, embed 3e-2, head 5e-4 | 1.1046 | 0.8187 | 1.3979 | 38.68 | 2.159 | 2.1% | 12.6% | 25.6% |
  | 30b 1024 context for the last 20% | 1.1061 | 0.8182 | 1.4021 | 38.38 | | | | |

  Seed noise at 3 hours is 0.0034 weighted BPB, more than the 0.002 assumed so far. Untied embeddings are inside the
  seed range on BPB and worse on chat loss after the SFT (2.137 and 2.159 vs 2.117-2.128), with 21M more parameters,
  so the third model keeps them tied. The 1024-context end costs 0.004 at 512 (366M tokens vs 372-392M), near noise;
  what it's for, a 1024-context SFT, isn't measured yet. Against the two 640 seeds (mean 1.1024), 16×704 is 0.009
  behind, about 2.5 times the seed gap, which supports 16×640; downstream, 16×704 is inside the 640 seeds' range.
  (chain_30's downstream step failed: sft.py reuses build_optimizers, whose config had no embed_lr; rerun as 31.)
- **Model size (27-28):** the three candidate shapes for the third model, 3 hours each with the full schedule,
  tokenizer v2 and mix 23a (one seed each):

  | | Parameters | tok/s | Tokens | Weighted BPB | FineMath | python-edu | Wikipedia | acc_norm mean |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 28a 12×512 | 48M | 59.5k | 643M | 1.1063 | 1.0043 | 0.8141 | 1.4027 | 38.48 |
  | 28b 16×640 | 84M | 34.5k | 372M | **1.1041** | **1.0028** | 0.8152 | **1.3987** | 38.43 |
  | 27a 16×704 | 101M | 27.8k | 300M | 1.1118 | 1.0113 | 0.8240 | 1.4068 | 39.30 |

  acc_norm (hellaswag / piqa / arc-e / arc-c): 29.0 / 60.4 / 42.3 / 22.2, 28.8 / 60.0 / 42.3 / 22.7 and 28.5 / 61.3 /
  42.8 / 24.6; standard errors are 0.5-1.2 points, so the benchmarks don't separate the sizes. At 3 hours 16×640 is
  best by 0.0022 over 12×512 (inside single-seed noise) and 16×704 is 0.0077 behind. A 24-hour run has 8 times the
  compute, which moves the best size up, so 12×512 is already ruled out: it ties at 3 hours and gets relatively worse
  with time. 16×640 gets about 3.0B tokens in 24 hours (16×704: 2.4B), which takes ClimbMix, FineMath and python-edu
  slightly past one epoch on the tokenized-v2 data (835M, 623M and 383M tokens). Train loss curves are too noisy at
  matched time fractions to show where 640 and 704 would cross.

  Downstream check (29: the same short SFT on each, then GSM8K and SVAMP with the Python tool and SQuAD reading on
  1,359 items):

  | | SFT minutes | Chat val loss | GSM8K | SVAMP | Reading |
  |---|---:|---:|---:|---:|---:|
  | 12×512 | 12.0 | 2.157 | 1.7% | 9.9% | 19.3% |
  | 16×640 | 19.8 | **2.128** | 2.4% | **13.3%** | 21.3% |
  | 16×704 | 23.7 | 2.139 | **3.0%** | 12.2% | **23.8%** |

  Standard errors are about 0.4 points on GSM8K and 1.1 on SVAMP and reading, and reading varied by 8 points between
  base seeds at 45 minutes, so only 12×512's last place on every column is clear. 16×640 and 16×704 split the columns.
  The third model is 16×640: best BPB and chat loss at 3 hours, level with 16×704 downstream, about 20% more tokens
  and post-training steps in the same time, and less memory for 1024-token context.
- **Tokenizer v2 (26):** stem32k-v2 is trained like stem32k (32k BPE, one token per digit, the same special tokens)
  but on FineWeb-Edu, FineMath, ClimbMix and python-edu: 3.54 bytes per token on python-edu instead of 3.04, and
  within 1.5% elsewhere. The combined mix 23a on each tokenizer, three seeds each (45 minutes; the downstream SFT data
  re-tokenized for v2, so its reading check keeps 1,359 items instead of 1,417):

  | | Weighted BPB | FineMath | python-edu | Wikipedia | acc_norm mean | GSM8K | SVAMP | Reading |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | stem32k (23a, s1338, s1339) | 1.1958 | 1.1070 | 0.9303 | 1.4906 | 36.45 | 1.5% | 9.0% | 18.1% |
  | stem32k-v2 (s1337-s1339) | 1.1949 | 1.1032 | 0.9093 | 1.4920 | 36.75 | 1.8% | 8.6% | 16.8% |

  Seed ranges: weighted BPB 1.1952-1.1967 vs 1.1941-1.1960; python-edu 0.930-0.931 vs 0.908-0.911; FineMath
  1.106-1.108 vs 1.102-1.105. The new tokenizer is clearly better on code (-0.021 BPB) and slightly on math text
  (-0.004), even on FineWeb-Edu, and slightly worse on Wikipedia (+0.0014). Benchmarks and the downstream check are
  the same within seed noise (SVAMP ranges 8.6-9.7 vs 7.0-10.3, reading 16.9-19.9 vs 15.2-19.6). Chat val loss is
  per token, so it isn't comparable across tokenizers. A small, safe gain where the third model needs it (the math
  tool is Python), so the third model uses stem32k-v2.
- **21a-b (recurrent):** model.py's `mixer=recurrent` is a Mamba-2-style linear RNN (per-head data-dependent decay,
  short causal convolution, gated and normalized output) computed in 64-token chunks in plain PyTorch. Without a tuned
  kernel it trains at about 40k tok/s instead of 58k, so these runs train for 19a's 158M tokens (`token_budget_M`,
  with the schedules following tokens) rather than 45 minutes. At equal tokens the RNN is 0.029 behind 19a and the
  hybrid 0.013 behind; Python, which copies names and structure from earlier in the file, shows the biggest gap
  (1.64 and 1.58 vs 1.52). Benchmarks are within noise of 19a: 35.85 and 35.86 vs 35.98.

  Recall check: reading SFT at 512 context on each (the 46k of 92.6k reading conversations that fit, 347 steps at
  SFT defaults), then the SQuAD reading check on the 1,417 of the first 3,000 validation items that fit: the question's
  paragraph is among 3 search results read before the answer.

  | | 19a (attention) | 21a (recurrent) | 21b (hybrid, 2 of 12 attention) |
  |---|---:|---:|---:|
  | SQuAD answer correct | 15.8% | 8.1% | 11.6% |
  | Chat val loss after the SFT | 2.441 | 2.561 | 2.500 |

  The recall gap is there at this scale: the RNN finds the answer in a passage half as often as attention, and two
  attention layers recover about half the gap. That's the setting for the reread tool (RESEARCH.md).
- **19a:** BatchedMuon computes torch.optim.Muon's update but runs Newton-Schulz on same-shape matrices as one
  batched matmul: 99.6 ms per step instead of 173.5 ms on 16×704's matrices, and as close to an fp64 reference as
  torch's version (1.06-1.09% relative difference vs 1.09-1.36%, both bf16 rounding). At 12×512 it gives 58.4k tok/s
  vs 56.0-56.8k for 15a and 16a, and 1.1732 vs their 1.1765 average. The update is the same, so the gain is free
  speed and the BPB difference is mostly noise plus 3-4% more tokens. Generation now refills finished rows with the
  next prompt (continuous batching): 512 RL-style samples take 8.9 s instead of 20.8 s, and greedy GSM8K and SVAMP
  scores are unchanged within error.

- **00 → 01:** the baseline ran while dataset downloads were using the CPU and disk. Uncompiled runs without
  downloads reached about 33.2k tok/s, so the clean compile speedup is closer to 26% than 31%.
- **Noise:** 02 and 02b differ only by seed and are 0.0061 apart (0.0043 on FineWeb-Edu, 0.0105 on FineMath).
  That's one pair of runs, so a rough estimate. Working rule: a single-run gain under **0.01** is not treated as real.
- **02:** the 1e-3 seeds average 1.3211, about 0.006 better than 01, which is inside the noise margin. The schedule
  is kept because it costs nothing, but its gain is unproven. FineMath looking worse in 02 is also within noise.
- **02c:** 1e-3 and 5e-4 can't be told apart. 5e-4 is carried forward as the safer choice for longer runs.
- **03:** batch size is the first change after compile to clear the noise margin. BPB by effective batch at the
  same LR and token count: 8 → 1.4023, 16 → 1.3199, 32 → 1.2809.
  Continuing at LR 5e-4: 64 → 1.2812 (tied with 32), 128 → 1.3096. With only about 1.7k steps, 128 likely has too
  few updates at this LR, and its 200-step warmup takes 12% of them. LR needs rechecking at larger batches.
  All four batch-64+ runs (03c-f) ran about 6% slower than 03a (40.5k vs 43.1k tok/s). Since it repeats, it looks
  systematic rather than random, but the cause is unknown and accumulation shouldn't cost this much.
- **03e/03f:** at batch 64, raising the peak LR from 5e-4 to 1e-3 gains 0.0208 (0.0205 over 03a, the previous best).
  1e-3 and 2e-3 tie. Batch 64 at 1e-3 is the new base recipe.
- **04:** Muon gains 0.0246 over AdamW despite about 8% lower throughput (37.6k vs 40.6k tok/s). LR 6e-3 is far too
  high. LRs are in `match_rms_adamw` units, and AdamW stays on the embeddings and norm scales at 1e-3.
  By Muon LR: 1e-3 → 1.2308, 2e-3 → 1.2358 (within noise), 3e-3 → 1.2491, 6e-3 → 1.3776. 5e-4 is untested.
- **04e:** Muon LR is bracketed, with 5e-4 → 1.2393 on the low side of 1e-3. Muon at 1e-3 (04c) stays the base recipe.
- **05:** compared against 04c (1.2308). QK-norm's 0.0076 gain is under the noise margin and needs a second seed.
  Zero-init is a tie (0.0014). Untied embeddings are 0.0156 worse despite 16.8M more parameters, so rejected.
- **QK-norm accepted:** paired by seed it gains 0.0076 and 0.0100, averaging 1.2217 vs 1.2305 for the base recipe, and
  improves both sources in both seeds. The base recipe's two seeds are only 0.0007 apart here, against 0.0061 in the
  AdamW pair, so noise varies by recipe. QK-norm becomes part of the base recipe, with a gain of about 0.009.
- **06:** GQA is a tie on score against the base recipe's 1.2305, despite 4-6% more tokens and 5-8% fewer parameters.
  It stays off for now and may be worth revisiting for sizing or faster generation. GQA with QK-norm is untested.
- **07:** compared against QK-norm's 1.2217. ReLU² and MLP width 1365 tie on score but are cheaper, ReLU² by a lot
  (16% fewer parameters, 11% more tokens). The factorized head is 0.0068 worse without being cheaper than ReLU².
- **Looped transformers:** equal compute (07d) is 0.0088 worse with no gain anywhere, and more depth (07e) is 0.0309
  worse because it sees about 28% fewer tokens. Both dropped for pretraining.
- **ReLU² accepted:** paired by seed it gains 0.0039 and 0.0065, averaging 1.2165 vs 1.2217, and it's cheaper. Identical
  recipes also varied in throughput (42.0k vs 43.8k tok/s), which likely contributes to the gap between seeds.
- **08b/08c:** both tie 07a, the same-seed comparison, gaining 0.0037 and 0.0029. A wider MLP and GQA stay off for now.
  Both are worth another look when choosing model shape on longer runs.
- **09:** none clears the margin against the base recipe's 2-seed average of 1.2165. Comparing against 07a alone would
  flatter them, because it ran slower (42.0k tok/s). 09c and 09d ran at 08a's throughput and don't beat 08a's 1.2136.
- **09b:** far worse, but not a fair test of the speedrun's technique. Every window starts at a document start here,
  so the model rarely sees text past the first 512 tokens of a document, unlike the mid-document windows in val.
  The speedrun aligns only the start of a stream that then runs through documents in order.
- **Throughput:** identical recipes vary between about 42k and 44k tok/s, and 09b's 41.8k interval overlapped a CPU
  spike from other work, costing about 0.4% of its tokens.
- **10a/10b:** the bundle averages 1.2120, a gain of 0.0046 that's positive in both seeds (0.0061 and 0.0029) but well
  short of the 0.01 set beforehand, so it's not accepted. EMA also adds about 0.7GB of memory.
- **10c-e:** against 1.2165, the accumulation schedule gains 0.0079, which needs a second seed. The sequence length
  schedule (0.0041) and embedding skips (0.0011) tie.
- **Batch schedule accepted:** effective batch 32, then 64 at 40% and 128 at 70% scores 1.2086 and 1.2085, averaging
  0.0080 better than 1.2165. Paired gains are 0.0107 and 0.0051, it improves both sources in both seeds, and it's free.
- **11b:** the bundle adds only 0.0011 to the batch schedule while costing memory and speed, so it's dropped.
- **11c:** 0.0037 better than the batch schedule alone, the lowest score yet, but it needs a second seed.
- **11d/11e:** higher Muon momentum ties. The bigram table is 0.0051 worse despite 70% more parameters, so it's rejected
  at this scale, though it may need more tokens to fill such a large table.
- **12a:** the sequence schedule is 0.0015 worse on this seed, after being 0.0037 better on the other. It averages 1.2074,
  a tie with the batch schedule alone, so 11c's lead was noise and it's rejected.
- **12b:** the largest gain since Muon, 0.0170 better than 1.2086, with 23% more tokens because most of the head isn't
  computed for the first 70%. BPB is still scored with the full softmax. It's being repeated on a second seed.
- **12c:** untying late is 0.0058 worse and adds 67MB to the checkpoint, so it's rejected at this length.
- **12d:** a tie on BPB at 1.2080, with 17% fewer parameters, 15% more tokens per second and 4.5GB peak memory instead of
  6.5GB. It scores better on FineMath (1.1351 vs 1.1464) and worse on FineWeb-Edu (1.2393 vs 1.2352). The score covers
  approximately the same val text as other runs, since the evaluated prefix is set in tokens.
- **12e:** the wider batch schedule is 0.0083 worse, so 32, 64 and 128 stays.
- **Sampled softmax accepted:** 1.1916 and 1.1922, averaging 1.1919, with paired gains of 0.0170 and 0.0163 on both
  sources.
- **13b/13c:** 512 random tokens ties 2,048 at the same speed, probably because each batch's own targets dominate the
  candidate set. 8,192 is 0.0053 worse and slower.
- **13d:** sampling until 85% gains 0.0034 on the same seed, which needs a second seed.
- **13e:** with sampling, 16k is 0.0063 worse than 32k, losing on FineWeb-Edu (1.2295 vs 1.2196) and tying on FineMath.
  The head is already cheap, so 16k's speed advantage shrinks to 7%.
- **Sampling until 85% accepted:** 1.1882 on both seeds, 0.0037 better than 1.1919 on average (paired 0.0034 and
  0.0040), better on both sources in both seeds, and faster. It's under 0.01, but like the batch schedule it's
  consistent and free, unlike the 10a bundle, which also cost memory and speed.
- **14b/14c:** sampling until 95% is 0.0082 worse, and sampling throughout is 0.0674 worse, so the model needs a
  full softmax phase of roughly 15% to calibrate across the whole vocabulary.
- **14d:** sampling only each batch's targets plus one random token ties 2,048 (1.1874 vs 1.1882) at 4% more tokens per
  second. It's a simplification rather than a gain, so 2,048 stays for now.
- **14e:** momentum warmup ties (0.0015 better). The ramp is from memory of the speedrun, not checked against its code.
- **Value residual accepted:** 0.0112 better than 1.1882, better on both sources, past the 0.01 margin for a single
  run. Every layer after the first blends the first layer's attention values into its own, with a learned weight per
  layer that starts at 0.5 (ResFormer). A second seed is running as a check.
- **At 120 minutes:** the 13d recipe leads 07a's by 0.0215, against 0.0283 at 45 minutes (1.1882 vs a 1.2165 average),
  so about three quarters of the gain holds at 2.7 times the length. 13d processed 31% more tokens.
- **16a:** value residual repeats on the second seed, 0.0123 better than 14a. The two seeds average 1.1765.
- **16b/16c:** probes for the long run, measuring speed and memory only. Peak memory is 8.4GB at 16×640 and 9.2GB at
  16×704, both inside 12GB. Their speeds include recompiles at each phase change, so they slightly understate a long run.
- **17a:** mix annealing ties at 0.0013 better, and all of it comes from FineMath (1.1031 vs 1.1081) while FineWeb-Edu
  is flat (1.2068 vs 1.2065). It shifts the model toward the source it sees more of at the end rather than improving it
  overall, so it's rejected. A first attempt hung on the GPU for 2.5 hours and was rerun from scratch.
- **17b-d:** at 16×704 the current LR of 1e-3 (AdamW and Muon) is best. 0.7× is 0.0122 worse and 1.4× is 0.0043
  worse, so the LR carries over from 12×512. Speed varied from 24.6k to 26.0k tok/s between identical shapes, so part
  of 1.4×'s gap is its 5% fewer tokens.

## Benchmarks

Scored by total log-probability of each option with `3060lm/evaluate.py`, as accuracy ± standard error.

| Benchmark | Chance | 00 baseline | 08a | 12b sampled softmax | long-704 (24h) |
|---|---:|---:|---:|---:|---:|
| HellaSwag (n=10,042) | 25.0% | 25.95 ± 0.44% | 26.37 ± 0.44% | 26.35 ± 0.44% | 28.62 ± 0.45% |
| PIQA (n=1,838) | 50.0% | 55.39 ± 1.16% | 56.96 ± 1.15% | 56.69 ± 1.16% | 62.13 ± 1.13% |
| ARC-Easy (n=2,376) | 25.0% | 34.26 ± 0.97% | 41.16 ± 1.01% | 42.21 ± 1.01% | 51.09 ± 1.03% |
| ARC-Challenge (n=1,172) | 25.0% | 16.81 ± 1.09% | 18.86 ± 1.14% | 17.75 ± 1.12% | 21.25 ± 1.19% |

Among the 45-minute runs, only the gain on ARC-Easy from baseline to 08a is clearly larger than its error, and 12b's lower
BPB doesn't show up on any benchmark. The 24-hour run clears its error on HellaSwag, PIQA and ARC-Easy; ARC-Challenge is
still below chance. Summed log-probability favors short options, and on
ARC-Challenge always picking the shortest option scores 22.7% and the longest 27.8%, which partly explains the
below-chance score. The models score below even the shortest-option rule, so length isn't the full explanation.
The bias applies to both models, so compare them with each other rather than reading these as absolute ability.

