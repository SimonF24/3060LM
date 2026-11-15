# Research Notes

The plan and the ideas behind it. Measured scores are in [RESULTS.md](RESULTS.md). When a backlog item gets run, move its outcome there and remove it here.

## Speedrun Backlog

In rough priority order. Each item gets a 45-minute run against the current best recipe, and a single-run gain under 0.01 BPB needs a second seed before it's accepted.

| Idea | Why try it | Source |
|---|---|---|
| Multi-token prediction | Extra training signal per token | NanoGPT speedrun #53 |
| Profile the throughput gap | Effective batch 32 ran at 43.1k tok/s and 64 at 40.5k, for an unknown reason | Our runs |
| Profile real GPU time per component | The compute shares here are FLOP estimates, not measurements | Our runs |
| Quality curriculum | Order FineWeb-Edu by its edu score, or save the top scores for the warmdown. Needs re-tokenizing with scores; mix annealing alone tied (17a) | Curriculum and annealing literature |
| NVIDIA ClimbMix dataset | Cut nanochat's time-to-GPT-2 from 2.76 to 2.02 hours, but needs its own comparison | nanochat |

**Revisit on longer runs, since 45 minutes can't settle them:** model size and shape, untied embeddings, GQA, wider MLPs.

**Recurrent models and exact recall** (exploratory; unlikely to beat the Transformer on our benchmarks, but they ask a
question of their own):
1. **A linear RNN at speedrun scale.** model.py's `mixer=recurrent` replaces attention with a Mamba-2-style linear
   recurrence (per-head data-dependent decay, short convolution, gated output), computed in 64-token chunks in plain
   PyTorch. Compare BPB with 19a, and a hybrid keeping attention in 2 of 12 layers. At 512 context attention is only
   about 10% of the compute, so this is about quality and the fixed-size state, not training speed. A Triton kernel
   library (flash-linear-attention) would be faster, if installed.
2. **Is there a recall gap?** Reading SFT at 512 context on each, then the SQuAD reading check: the answer is in a
   passage read before the question, which an RNN must have kept in its state.
3. **A reread tool.** `>>> reread("phrase")` feeds back the earlier sentence containing the phrase, so the RNN can pull
   exact text into its state after it knows the question, the way search pulls in Wikipedia. Demonstrations come from
   SQuAD, where the answer's sentence is known. Recurrent models are known to recall much better when shown the context
   twice, so a targeted reread should help.
4. **Bidirectional reading.** A prefix model reads the prompt in both directions, so the passage is processed knowing
   the question, and generates left to right. Needs a matching pretraining objective (random prefix/continuation
   splits), so it comes after 3.

**Vision (later, on model 3's base):** a small VLM by the LLaVA recipe. A frozen pretrained encoder (SigLIP-B, about
90M parameters) with its image features computed once and pooled to about 64 tokens per image, a projector trained on
captions, then visual instruction SFT of projector and LM. Training an encoder from scratch is out of reach on one GPU;
SmolVLM-256M (a 93M encoder with a 135M LM) shows the size can caption and answer simple visual questions. Expect weak
OCR and counting. About 6-8 GPU-hours and 30-50 GB of images (ask before downloading). Evals: VQAv2, ScienceQA-IMG,
ChartQA. The borrowed encoder must be stated plainly, as TinyGSM's generated data is.

**Low priority:**
- **Linear attention and SSMs:** attention itself is only about 10% of forward FLOPs at 512 context, and lookup precision matters for the search idea. Worth another look if contexts grow well beyond 512, likely as a hybrid.
- **Test-time looping:** looped layers lost in pretraining (07d, 07e). Could still be tested for RL, where more thinking per token might help.

## Long-Run Plan

A 24-hour run sees about 30 times the tokens of a speedrun, and speedruns favor whatever learns fastest early on.

**Done:** one 24-hour run at 16×704 reached 0.9838 BPB (see [RESULTS.md](RESULTS.md#long-run)). The table below is what
the size decision was based on.

| Shape | Parameters | Measured tokens/s | Tokens in 24h | Tokens per parameter | Peak memory |
|---|---:|---:|---:|---:|---:|
| 12×512 | 48M | 56.8k | 4.9B | 102 | 6.6GB |
| 16×640 | 84M | 30.4k | 2.6B | 31 | 8.4GB |
| 16×704 | 101M | 26.0k | 2.2B | 22 | 9.2GB |

Speeds are with the current recipe: 16a, the 16b probe, and 17b's 60-minute run. The 16×640 figure comes from a
10-minute probe, which includes recompiles at each phase change, so it's a slight underestimate. LR 1e-3 is still best
at 16×704 (17b-d). The Chinchilla rule of thumb suggests about 20 tokens
per parameter. 12×512 would need more than the 4.17B tokens on disk.

Ready to use: checkpoint and resume, periodic val BPB, and 4.17B tokens in `data/tokenized-full` with the same val sets as the speedruns.

## Post-Training Plan

1. **SFT:** teach the chat format and tool syntax.
2. **Tools on math:** calculator or restricted Python on GSM8K, the most proven part of the plan.
3. **Search with abstention (exploratory):** see below.
4. **Live web:** a demo only, once the behavior works offline.

### Search With Abstention

The idea: give the model search and code tools, then use RL that rewards correct answers, penalizes wrong ones and gives partial credit for "I don't know". This could limit hallucination and reduce how many facts the weights must store.

**The open question:** nothing we found tests whether a model too small to store many facts can make up for it with retrieval. The smallest models in that work are 1-2B parameters, and ours would be about 0.1B. The experiment to run is closed-book vs. open-book accuracy as model size shrinks. This came from a few searches, so it isn't proof that nobody has tried it.

**Design decisions so far:**
- **Search:** use an offline Wikipedia index with BM25 for RL, because live search is slow, rate-limited and not reproducible.
- **Rewards:** start with short-answer datasets that can be checked (TriviaQA, Natural Questions, HotpotQA). Free-form claims would need a claim checker.
- **Confidence threshold:** with +1 correct and 0 abstain, a penalty of t/(1−t) for a wrong answer means the model should answer only above confidence t. So −1 gives 50%, −3 gives 75% and −9 gives 90%.
- **Failure modes:** start with a mild penalty to avoid collapse into always abstaining, and add a small cost per search to prevent spam. Include decline examples, because RL can erode abstention.
- **Retrieved text:** mask it during training for stability, as Search-R1 does.
- **Code execution:** sandboxed, with no network or file access.
- **Metrics:** precision when answering, coverage, and closed-book vs. open-book accuracy.
- **Early go/no-go check:** after SFT, measure how often the model extracts the right answer when handed the correct passage. If that's poor, RL won't save it.

### Outcome for the first model

The early go/no-go check above was the right one, and it said no. After search SFT, the model answered correctly on
3% of questions whose answer was in its top 3 passages (and abstained on 88% of them, as often as on questions whose
answer wasn't there). RL with +1 / 0 / -1 collapsed to always abstaining within 19 steps. A curriculum (wrong answers
free for 60% of the steps) got it answering, but only about 9% of answers were right, so once the -1 penalty came
back it abstained on 98% of questions. Confident wrong answers fell from about 100% to 1.8%, but nothing was gained in
correct answers. Details in RESULTS.md.

**For the next model:**
- **Reading first.** Teach answer extraction before search: SFT on extractive QA (SQuAD-style passage + question →
  span), or put such data in the pretraining mix. Run the go/no-go check (accuracy when handed the right passage)
  before any search RL; it needs to be well above 50% for +1 / 0 / -1 to pay.
- **Easier retrieval output.** A shorter snippet around the best match, or the top passage only, gives the model less
  to read.
- **Reward for the transition.** If extraction is good but not great, a smaller penalty (-0.25 means answer above 20%
  confidence) could hold coverage while still discouraging guesses.
- **More math and code.** TinyGSM scaled well (1 shard: GSM8K 10.5%; 8 shards: 30.6%), so all 17 shards and code
  data are the most reliable gains for the post-training budget.

### Expectations for RL

Models much larger than ours still score low on GSM8K: about 16.5% at 1.38B parameters and 2.2% at 1.12B, per their model cards, which we haven't verified. Treat RL at about 100M parameters as an experiment that could fail. Single-GPU RL also reportedly diverged with linear LR decay and needed cosine, so start with cosine.

## Prior Art

Reviewed on 2026-11-04. The field doesn't move fast enough to need a re-check for every experiment. Only the first three were read directly, and the rest are from search excerpts.

**Speedruns and challenges**
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): 8×H100 speedrun. Its record table is the best list of techniques, but many records bundle several changes.
- [Parameter Golf](https://github.com/openai/parameter-golf/): 16MB size limit, scored in BPB.
- [nanochat](https://github.com/karpathy/nanochat): full pipeline, including a Python tool module and the CORE benchmark.

**Not applicable to us:** FP8 and Flash Attention 3 (need newer GPUs), multi-GPU communication, quantization (for Golf's size limit), and test-time training (helps compression scores, not a chat model).

**Small models on limited hardware**
- [Cramming](https://proceedings.mlr.press/v202/geiping23a/geiping23a.pdf): one consumer GPU for one day, but a masked model, not a causal one.
- [Marcolini nanochat-d24](https://huggingface.co/Marcolini/nanochat-d24-base-champion): 910M base model on a 12GB RTX 4070, about 465 GPU-hours.
- [Nekochu nanochat-d24](https://huggingface.co/Nekochu/nanochat-d24): 1.38B full pipeline on an RTX 5090, with GSM8K rising from 10.2% to 16.5% through RL.
- [Pretraining and RL study](https://arxiv.org/pdf/2504.07912.pdf): from-scratch 150M and 1B models used to study RL on math.
- [mathLM](https://github.com/samitmohan/mathLM): 40M parameters with pretraining, SFT and GRPO. Closest to our size.
- [TinyMathReason-1B](https://huggingface.co/himanshunakrani9/TinyMathReason-1B-grpo): 1.12B, with GSM8K reaching 2.2% and mode collapse in its RL traces.

**RL for search and abstention**
- [To Answer or to Abstain](https://arxiv.org/pdf/2607.10738): abstention-aware RL for search agents. Closest to our idea.
- [TruthRL](https://www.emergentmind.com/papers/2509.25760): GRPO with +1, 0 and −1 rewards.
- [MASH](https://arxiv.org/pdf/2510.01152v1): charges for each search, so searching tracks what the model doesn't know.
- [Small Models Learn to Call](https://neurips.cc/virtual/2026/171213): at 1-2B, RL improved tool calling but eroded abstention, which decline examples and a light call penalty largely fixed.
- [Search-R1](https://arxiv.org/abs/2503.09516): the established recipe for search RL.
- [Behaviorally Calibrated RL](https://arxiv.org/html/2512.19920v1): trains across risk thresholds, and reports smaller models calibrating well.
- [KARL](https://dev.to/gentic_news/karl-rl-framework-cuts-llm-hallucinations-without-accuracy-loss-414c): estimates what the model knows, so abstention is only rewarded where appropriate. Secondary write-up.
- [Why Language Models Hallucinate](https://openai.com/blog/why-language-models-hallucinate/): the case that scoring which rewards guessing drives hallucination.
