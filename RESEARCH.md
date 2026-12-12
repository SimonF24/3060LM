# Research Notes

The ideas behind the experiments, and what's left to try. Measured scores are in [RESULTS.md](RESULTS.md), the summary in
the [README](README.md).

**Status (December 2026):** the fixed-budget model is finished, so the [practical list](#practical) is closed and kept as
a record of what was tried and why. The [research ideas](#research-ideas) are next, starting with recurrent depth (item
4). The long-run and post-training plans near the end were written before the first model and are kept for history.

## Backlog

Two lists, judged differently, with retrieval in between:
- **Practical:** changes that could improve the next model under the project's fixed budgets of 24 hours of
  pretraining and 24 hours of post-training. Judged at equal time. In the order they should be done.
- **Research ideas:** questions that are interesting whether or not they win at equal time on this GPU. Judged at
  equal tokens, and on the ability each one tests (recall, planning). Expected to lose to the main line. Run them when
  the GPU is otherwise idle, or when one is chosen on purpose.

## Practical

**Closed on 2026-12-11:** the fourth model (rl-vote-read-r1-v4, RESULTS.md) is the final one for the fixed budgets, and
work moves to the research ideas below. A fifth base with more TinyGSM was considered and not run: the fourth model
saw about 1.4B TinyGSM tokens (230M in pretraining, 1.2B in SFT), and raising that to about 1.8B with a 15-shard SFT
left the final score level. Expected gain 0-2 GSM8K points, against a standard error of about 1.9 on a difference, for
two days of runs. What could reopen it: a 3-hour run with about twice the pretraining TinyGSM that beats 39h's recipe
by 6 or more GSM8K points after the short SFT (about half of the last such gain survived full post-training).

Measurement items 1-3 of the 2026-11-15 review and the tokenizer and mix steps of the third model are done (22-26 in
RESULTS.md).

### Measurement

1. **Risk-coverage curve for QA.** QA RL only moved the answering threshold. On rl-v2, measure whether the answer's
   log-probability, or agreement among 8 samples, separates right answers from wrong ones. If it does, abstention
   becomes a threshold set at inference with no training, and the curve replaces the single +1 / 0 / -1 score.
2. **Target-text validation BPB.** Done (`targetval.py`, RESULTS.md): GSM8K training solutions, MBPP training
   problems and python-edu docstring functions. Within a data recipe they repeat FineMath and python-edu BPB
   (r 0.97-0.9997) and predict downstream no better. They differ where the data near the end of training is aimed at
   the task: mid-training is 0.005-0.011 worse on general BPB but 0.047 better on GSM8K solutions, as downstream
   agreed. So it's the judge for item 3. Not yet tried: a chat-format set, and code sets for a recipe with targeted
   code data.
3. **Data tests from the start of the warmdown (Llama 3's annealing test).** Save the checkpoint where the 40%
   warmdown starts once, then run each candidate warmdown mix from it, at about 40% of a full run's cost. It asks
   "is this good data to end on?" rather than "is this good data throughout", which is the right question for
   targeted sets (math, code, chat, reading) and for the mid-training mix, and it works only with item 2's
   target-text numbers, since general BPB counts these as a loss. One fixed checkpoint also takes seed noise out of
   the comparison: differences come from the warmdown alone.
   First run (37, RESULTS.md): from one 3-hour trunk, 25% TinyGSM in the last 20% gains 0.023 on GSM8K-solution BPB
   and GSM8K +2.0 / SVAMP +4.1 after the short SFT; a 20% warmdown in place of 40% ties on general BPB and gains on
   everything task-like (chat loss -0.048, GSM8K +2.1); Luo et al.'s floor at a third of the peak plus EMA loses
   everywhere. Replicated on a second trunk (38): the TinyGSM mix on the 20% warmdown nearly doubles GSM8K after the short
   SFT (10.3% / 10.1% vs 5.5% / 6.1%), SVAMP +7-8, chat loss -0.046, for +0.0115 general BPB. The recipe for a fourth
   base; open: the TinyGSM share (above 25%?) and whether it should start before the decay.
   Answered (39): with the same TinyGSM tokens, starting at 60% (15%, then 25% in the decay) beats 40% in the decay
   alone: GSM8K 14.9% vs 12.4% (10.3% for F), SVAMP 30.5% vs 26.6%, for +0.002 BPB over F against +0.0115. Earlier
   than 60%, and the share there, need full 3-hour runs (before the save point).
   Answered (40): with the same TinyGSM tokens, starting at 0% or 40% ties starting at 60% (two seeds for 0% and 60%:
   GSM8K 13.7% / 13.7% and 14.9% / 14.6%), so the recipe is TinyGSM before the decay, timing flexible. Next for this
   line: a fourth 24-hour base on H's schedule.

### Base model for the third model

Chosen: tokenizer v2, mix 23a (FineWeb-Edu 30, ClimbMix 30, FineMath 25, python-edu 15), 16×640 (27-28), tied
embeddings (30), mid-training (32).

All three steps are done: the 24-hour run is next. Mid-training (32): the last 20% at 1024 context with 35% task-like
data in the chat format gains 0.04-0.05 chat loss and 4-5 reading points after SFT for 0.007 web BPB. At 24 hours
that stage is about 210M task tokens, more than the 85M built for the test, so the 24-hour source needs more TinyGSM
and chat, and SQuAD reading would repeat about twice.

### Speedrun ideas

Each item gets a 45-minute run against the current best recipe, and a single-run gain under 0.01 BPB needs a second
seed before it's accepted.

| Idea | Why try it | Source |
|---|---|---|
| Multi-token prediction | Extra training signal per token, and a little pressure to plan beyond the next token. Gloeckle et al. (2024) found it hurt models under about 1B parameters, so expect a loss at our size | NanoGPT speedrun #53 |
| Polar Express coefficients and NorMuon | Tried (35-36, RESULTS.md): Polar Express ties; NorMuon gains 0.001 at 45 minutes (both seeds) and again at 3 hours (every source), a tenth of the margin: with free value residual on the new recipe (41): -0.0027 / -0.0030 BPB on two same-seed pairs, downstream a tie; kept for the fourth base | NanoGPT speedrun |
| Batches loaded on a background thread | Tried (35): 3% slower, the thread competes for the GIL; picking the sampled candidates on the CPU (no GPU sync) is within noise | Our profile |
| Fused full-softmax loss | Done (35-36, `--compile_loss`): head and loss compiled together, 2-2.5% faster and 0.7 GB (45-minute recipe) to 2.2 GB (24-hour recipe) less memory | Our profile |
| Profile the throughput gap | Closed (36): tok/s now rises with gradient accumulation (51.4k at 1 to 61.1k at 8); the 03 gap went with the code of the time | Our runs |
| Dynamic dense connections (MUDD, DeepCrossAttention) | Tried in part (33, RESULTS.md): dense per-head value residual over all earlier layers lost 0.016 (20% slower, and only layer 0's weight moved); unconstrained per-head weights on layer 0 alone gained 0.0020 on two seeds at no cost, and per-position weights on top about 0.0014 more for 2.5% of speed (within noise). A 3-hour check of free value residual (34a) ties: 1.1027 against 1.1041 / 1.1007. Closed. Original note: value residual was one of the largest speedrun gains, and the trained model's last four layers take 70-84% of their attention values from layer 0, so a richer cross-layer path should pay. MUDD generalizes it: per-position weights over all earlier layers' outputs, separately for each layer's query, key, value and residual inputs, claimed equal to 1.8-2.4x the compute. Cheapest steps first: value residual from all earlier layers with per-head weights, then input-dependent weights. Throughput is the risk | Xiao et al. 2025; Heddes et al. 2025 |
| Mixture-of-experts MLPs | Closed (RESULTS.md): with grouped-matmul experts at the dense model's active compute, 37-46% slower (31-37k tok/s against 58k), past the 15% stop line. Original note: our dense model sees about 35 tokens per parameter, the data-rich regime where MoE's extra capacity tends to pay, and fine-grained MoE helps even at small scale (Krajewski et al. 2024). The risk is speed: each expert's matmul gets only a few thousand tokens per micro-batch, and routing (top-k, sort, gather/scatter, load-balancing loss) costs extra without fused kernels; RL's batched decoding would also read most experts per step. Step 1 is a throughput check only (4-8 fine-grained experts, top-1 or top-2, active compute equal to the dense MLP, PyTorch's grouped matmul): stop if tokens/s drops more than about 15%, otherwise a 45-minute run | Krajewski et al. 2024 |
| Parallel attention and MLP | Tried (35): 2.6% faster but 0.005 worse on both seeds | PaLM, GPT-J |

**Revisit on longer runs, since 45 minutes can't settle them:** GQA, wider MLPs.

### Post-training

1. **Majority vote on math.** Done (RESULTS.md): 16 samples at T=1.0 vote GSM8K 46.8% and SVAMP 58.7% against
   greedy 40.4% and 55.1%, and pass@16 is 69% / 82%. Follow-ups: distil the vote back into the policy (SFT on
   majority-agreeing samples, or RL with the vote as a soft target), or a small verifier.
   SFT on majority-agreeing samples tried (sft-vote50-v3, RESULTS.md): GSM8K -2.5 at either threshold, so not as a
   final SFT, but followed by 100 RL steps it gives GSM8K 40.7% against 39.0% for the step-matched control (rl-vote50-v3).
   Untried: a second round (vote again from rl-vote50-v3), and RL with agreement with the majority as the reward.
2. **More reading data.** Piloted (RESULTS.md): 115k unused search demonstrations of our own beat 115k from MRQA, and both improve retrieved reading precision (62% / 60% vs 54%). Through the full chain: TriviaQA +0.058-0.059 (10.2% correct, the best so far), at the cost of more abstaining on the handed-paragraph check (rl-vote-read-r1-v3, rl-vote-read-r2-50-v3). Original note: 87,599 SQuAD questions give 37-39% extraction from a handed paragraph. The MRQA collection
   (NewsQA, TriviaQA and NQ with evidence, HotpotQA, SearchQA) is several times larger, and cloze questions made from
   the 21M Wikipedia passages on disk (hide an entity, ask for it) are unlimited and need no teacher. Also score
   reading with normalized F1, since exact match counts near misses as wrong.
3. **Abstention replay inside math RL.** Tried (rl-replay-v3, RESULTS.md): at weight 1 and 64 rows per step it holds
   abstention (TriviaQA precision 67% vs 60%) but costs 3.1 points of GSM8K. At weight 0.2 GSM8K is level (39.8% vs 40.4%) and QA is the same at every weight:
   fewer wrong answers and fewer correct ones, the same score, one stage and 1.1 h less. Done; a tie.
   **A small penalty for abstaining.** With -0.25 for "I don't know" instead of 0 (and -1 for wrong), answering pays
   above 37.5% confidence instead of 50%, which pushes against the over-abstaining seen so far. Use it as the abstention
   reward in any QA RL (this replay variant included) and as the threshold for relabelling with samples (answer if right
   in at least 37.5% of them). Greedy-only relabelling doesn't use the reward values. The score at -0.25 is reported as
   `score_025` beside the +1 / 0 / -1 one (RESULTS.md, after rl-abstain).
4. **Much more TinyGSM, moved partly into pretraining.** Checked in the paper (Liu et al. 2023, arXiv 2312.09241,
   2026-12-05): the 125M figure is the generator alone, pass@1 63.1% (Table 1; 350M 65.9%, 1.3B 68.2%), and the
   verifier is a separate step (125M+125M, best of 48: 68.9%; the 81.5% headline is 1.3B+1.3B). The base is
   Phi-1.5-tiny, pretrained on Phi-1.5's data (described only by reference). From random initialization the same
   fine-tuning reaches 53.1% at 125M (Appendix B, Table 2; setup not given), above our 41% after RL, so the gap isn't
   mainly the pretraining. Fine-tuning: Adam, LR 1e-4, batch 1024, up to 20k steps, over 12.3M question-solution
   pairs (11.0M unique questions, 1.8B tokens): about 20M examples, so roughly 1.6 passes and 3B tokens if examples
   aren't packed (epochs not stated). Their data ablation: going from a third to two thirds of the data gained about
   10 points, the last third little.
   Against our budget: sft-v3 trained about 1.36B tokens in total (chat, reading and search included) in 14 h, one
   pass over 12 of 17 shards. Their fine-tuning alone, at our 84M and 34k tok/s, would be about 25 h, more than all of
   post-training. So the realistic test is moving TinyGSM into pretraining time: a fourth base whose warmdown or
   mid-training is heavy in TinyGSM (the 24-hour run's last 20% is about 600M tokens, a third of it task-like now),
   sized with the warmdown data test (measurement item 3) and judged by GSM8K after the usual SFT and RL. Our own
   scaling still rises with data (1 shard 10.5%, 8 shards 30.6%, 12 shards and the rest 34.7% before RL).
5. **Bidirectional prompt attention in SFT (prefix-LM).** Tried (sft-bidir-v3, RESULTS.md): on a causally pretrained base it's worse almost everywhere (retrieved reading -3.2, GSM8K -3.0, chat loss +0.013); only bidirectional pretraining (research ideas) could tell if it helps. Original note: let prompt tokens attend to each other in both directions,
   so the passage is read knowing the question, and keep generation causal. A mask change, applied in SFT only, on a
   base pretrained causally. Test on SQuAD reading with the question first and last, and on GSM8K. Cheap enough to
   belong here; the full version with a matching pretraining objective is under research ideas.

**Low priority:** a quality curriculum (order FineWeb-Edu by its edu score, or save the top scores for the warmdown).
Needs re-tokenizing with scores, and mix annealing alone tied (17a). Easy-to-hard ordering has mostly failed in
the literature (BabyLM 2023: the most popular strategy, rarely beating baselines), and Luo et al. (ICLR 2026, "How
Learning Rate Decay Wastes Your Best Data") give a reason: an ascending curriculum beats shuffling at a constant
learning rate, but decay trains least on the best data, which comes last. Their fix, a gentler decay (ending well
above zero) plus averaging the last checkpoints, gained 1.6 benchmark points at 1.5B parameters. So the test here
should pair the curriculum with a shorter or shallower warmdown and checkpoint averaging, not our 40% warmdown to zero.

### RL with verifiable rewards (math and code)

**Where this section ended (December 2026).** Items 6-8 tried to give math RL more signal than a pass/fail reward
per reply: token-level credit (a teacher's log-probs, Monte Carlo values, a 9B model's fixes), better use of each
batch (dynamic sampling, several clipped updates), and a self-play detective game. Every signal that could be checked
was real (Monte Carlo and Gemma-2-9B find planted bugs 88-98% of the time; the detective learns its game), and none
moved GSM8K or SVAMP beyond the noise of plain GRPO reruns (39.7-40.3 / 54.5-56.6), while most cost 2-3x the time.
RL's gain comes in its first 50 steps whatever is added, so the limit looks like the 84M model's capacity rather than
the training signal. Closed at this scale; worth revisiting with a larger model, where rework from a known answer (the
"check the back of the book" loop) already works at 9B.

Math RL on GSM8K is the core of post-training; code has no RL and no eval yet. Every task here uses rl.py's reward
for unfinished replies (the lowest reward, since rl-v3 learned to ramble after answering) and its gradient-norm
logging. In order:

1. ~~**A code eval.**~~ Done (codeeval.py, RESULTS.md): HumanEval 4.9%, MBPP 4.6% for rl-abstain-v3 (0.6% and 2.0%
   for the second model, without code pretraining). Sampled at temperature 1, 43 of MBPP's 374 training problems pass
   at least once in 16 tries, too few for item 5 as planned.
2. **Code output prediction as an RL task.** Done (rl-code-v3, RESULTS.md): a traced-demonstration SFT then RL take
   held-out accuracy from 0% to 16% to 26%, flat after 150 RL steps, with no transfer to HumanEval/MBPP or GSM8K and
   SVAMP possibly 3 points lower. Not adopted. Worth revisiting only as a way to fix trace errors (a step-level reward
   from the real trace) or if code generation RL needs a warm-up task.
   The original idea: a short program, and the model says what it prints (CRUXEval-style),
   checked by running the program. Programs can be generated without limit (templates over arithmetic, strings, lists,
   loops and conditionals, filtered to those that run quickly and print one short line), the reward is exact, and it's
   much easier than writing code, so a small model gets signal. It trains the skill the math tool relies on: reading
   code and tracking state. Mix it into math RL as a second task (rl.py --tasks already mixes tasks) and check that
   GSM8K doesn't drop. Keep a fixed held-out set of generated programs as its eval.
3. **A wider math problem pool.** Tried (rl-tinygsm-v3, RESULTS.md): half of each step's problems from 24k unseen
   TinyGSM problems with 3+ steps ties rl-replay02-v3 on everything, and SVAMP slips after step 150 in both, so the
   pool size isn't what limits RL here (the gain comes in the first 50 steps either way). `--tasks=math,tinygsm` stays
   available. Outside sets (ASDiv, MAWPS) would need the same decontamination, and ASDiv-A is ruled out since SVAMP
   was built from it.
4. **Harder multi-step math.** MATH-style competition problems are probably out of reach at this size. Generated
   multi-step word problems with computed answers (more steps and quantities than GSM8K) are the realistic next level,
   and a curriculum by step count could keep the reward from going to zero.
5. **Code generation with tests.** MBPP's training split (374 problems) plus generated function-writing tasks with
   tests, rewarded by passing them. MBPP alone gives signal on only 43 problems (item 1), so this needs generated
   function-writing tasks with tests, or code SFT first (solutions to the generated tasks).
6. **Token-level credit from privileged context (self-distillation).** Diagnostic done (credit_study.py, RESULTS.md): with GSM8K's worked solution as context, the model's per-token log-prob difference separates wrong replies from right ones (AUROC 0.80) and lands hardest on unfamiliar numbers (3.9x chance); the answer alone barely helps (0.60). Training test done, negative: multiplying the signal into wrong replies' advantages (λ=1) collapsed math RL twice (GSM8K 37 to 0.8% at step 50), first by blaming the code fence (the teacher, shown a prose solution, objects to Python), then, with tool syntax unjudged, by the same drift to long prose that never ends. A balance check (credit_balance.py) then showed why: most of the teacher's per-token objection is to the reply's form (` (` and ` /` score as low in right replies as wrong ones), so it turns into a push against those tokens; extending the rule to right replies makes it worse. Only about a fifth of the signal differs by outcome. A per-token baseline and exact per-type centering (`--credit_debias`, `--credit_center`) still collapsed by step 20-23, while the same multipliers with delta shuffled within each reply trained like plain GRPO: the teacher's placement of credit itself is harmful, probably as a pull toward the prose reference's form. A reference in the reply's own format (TinyGSM's Python solutions) is worse (the teacher checks wording), SmolLM2-1.7B as an outside teacher is worse than the self-teacher (it reacts to the unfamiliar format), and self-judged delta shows no signal at 135M, 360M or 1.7B in their own prose format: the log-prob difference measures overlap with the reference, and bigger base models copy harder. Closed in this form. A credit signal that measures success instead of resemblance: Monte Carlo values of reply prefixes (VinePPO, Kazemnejad et al. 2024; Phi-4's pivotal token search), or an explicit error-locating critic trained on checkable data (item 8's planted-bug detective). A scalar reward says a reply failed, not where. Later (RESULTS.md, token-level credit, summary table): Monte Carlo line credit (`--mc_alpha`) localizes planted bugs at 88-96% and trains stably but ties plain GRPO at 2.4x the time; an answer-only teacher carries no usable information at 84M (wrong-information control), so on-policy distillation from it wasn't run. Rationalization (STaR) and reworking a failed attempt with the answer don't work at 84M or with Llama-3.1-8B, but do with Gemma-2-9B (38% of its never-solved problems vs 11% for fresh tries), and Gemma fixes our model's programs in one or two lines (96-98% of planted bugs, 37-49% of real mistakes). Training on about 400 of those fixes (in the vote SFT or a separate pass) is within noise of controls, and taught as reworks, our model doesn't learn to rework. Closed at this scale. To revisit with a larger model: the "check the answer and rework" loop, where the model reworks its own failed attempts toward the known answer and trains on the verified reworks; and, untested, Gemma's fixes as extra positive replies inside RL groups (needs fixes of the current policy's mistakes during training, about 5 min of Gemma per RL step).
   But a failure often carries information: the reference solution, the correct answer, a Python error or a failed
   test's stack trace. The same model, shown that context, can say which of the reply's tokens it now finds unlikely.
   Sample from the student p(y | question); score the sampled tokens under a frozen teacher q(y | question, context);
   train the student toward q token by token (reverse KL on its own samples, on-policy distillation in the style of
   GKD, Agarwal et al. 2024, with a privileged context instead of a bigger model; cf. context distillation, Snell et
   al. 2022), alone or added to the outcome reward. RL's gain here stops at step 50 while pass@16 is 69% against 40%
   greedy, the kind of gap a denser signal might close. Diagnostic first, no training: on wrong and right sampled
   replies, does log q - log p fall on the tokens where wrong ones go wrong (numbers that appear in neither the
   question nor the reference solution), and does it separate wrong replies from right ones? Context to try: GSM8K's
   reference solution, the answer alone, and, for code, the execution error. Risk: the teacher may only raise the
   final answer's tokens, so those are left out of the loss.
7. **GRPO refinements (DAPO, Dr. GRPO).** rl.py already has two of them: advantages are reward minus the group mean
   with no standard-deviation scaling (Dr. GRPO), and the loss is summed over tokens and divided by the step's trained
   tokens, so long replies aren't down-weighted (Dr. GRPO, DAPO). Not tried: several updates per batch with
   asymmetric "clip-higher" ratio clipping (DAPO; rl.py makes one on-policy update per batch, so it needs no clipping
   now), dropping groups whose replies all get the same reward and sampling more to fill the batch (DAPO's dynamic
   sampling; about 40% of groups give no signal here), and a KL-penalty sweep (kl_beta exists, used only in the first
   model's reading test). The question: does better RL get past the 50-step plateau, or is the plateau the model's?
   Also a reward variant, low priority: a group-relative length reward (shorter among a group's correct replies
   scores higher, as in Kimi k1.5) instead of a fixed per-token penalty, since it needs no λ and keeps its pull as
   replies shrink. Our math replies are already ~85 tokens, mostly the program, so there's little to gain here. Tested (RESULTS.md, GRPO refinements): dynamic sampling 41.7 / 54.5 GSM8K / SVAMP at 2.7x the time and 2 epochs × 2 minibatches with clip-higher 39.7 / 54.9 at 2.3x, against plain runs at 39.7-40.3 / 54.5-56.6; both within noise. The plateau isn't the optimizer's. Not run: the KL sweep, the length reward.
8. **Self-play with a verifiable game.** AlphaZero's game was the task and its rules picked the winner; for an LM the
   game has to be checkable without a judge and transfer to the task. Design rule: self-play adds something only when
   one player's output is the other's input. A race to solve the same problem (fewest tokens, say) has no interaction,
   so it collapses to a fixed objective and is just GRPO's group baseline. Pure zero-sum proposer-solver games
   degenerate (the proposer poses impossible tasks) unless constrained: Absolute Zero (2025) rewards the proposer for
   tasks the solver gets right about half the time. First version to try, the planted-bug game: a saboteur makes one
   edit (a number or operator) to a correct Python solution of a GSM8K-style problem, execution confirms the answer
   changes, and a detective must point to the edit. Zero-sum and checkable, the one-edit-that-changes-the-output rule
   keeps the saboteur honest, and the detective learns error localization, so it could replace the
   reference-conditioned teacher of item 6 as a per-token critic. Even random checked edits give the detective a
   supervised task, so it degrades gracefully at 84M. Others: proposer-solver on code output prediction (codegen.py),
   coder against tester. Related: debate (Irving et al. 2018), SPIN (2024), SPAG/adversarial taboo (2024), SPIRAL
   (2025), prover-verifier games (2024); the gains reported are on models of billions of parameters. Phase 0 run (RESULTS.md, planted-bug game): a detective trained on random planted bugs fixes 72% of held-out ones exactly (from 27%) and keeps 80% of clean programs (from 40%), but repairs the model's real mistakes no more often (1.7%) and leaves GSM8K / SVAMP at or below plain RL. Detection of planted bugs doesn't transfer to the model's own errors. Closed at this scale. Not run: a saboteur, rewarded for bugs the detective misses, which might come to resemble real mistakes; an Absolute Zero-style proposer on code tasks (the task is the program, so it's verifiable by construction; code output prediction with fixed problems tied).

## Retrieval instead of memorization

Between the two lists: a small model that knows little itself but answers through search, so its capacity goes to
reading and querying rather than stored facts. The Search With Abstention plan below is the first version; the offline
corpus (21M Wikipedia passages, BM25, `data/search`) rules out shortcuts like asking a bigger model. If this ever moves
to live web search, tools return documents people wrote, never generated answers (no AI summaries or chat endpoints).

Where it stands: reading, not retrieval, is the bottleneck. With the answer's paragraph handed to it the model is right
37-39% of the time; on real BM25 top 3 that contain the answer, 16-17%; on TriviaQA from its own searches, 12.8%
(rl-v2) or 7.5% with 7.8% wrong (rl-abstain).

1. **Retrieval-augmented pretraining.** Pack each training document with related Wikipedia passages found by BM25,
   in the same context (In-Context Pretraining, Shi et al. 2023), so from the first step the model learns that related
   text earlier in its context pays off. A candidate ingredient for mid-training (base-model item 1), compared on the
   downstream reading check. RETRO, with retrieval built into the architecture, is the heavier research version.
2. **Open-book vs closed-book as size shrinks.** Nothing found tests whether retrieval makes up for missing knowledge
   below about 1B parameters. Start with reading at the three 3-hour sizes (29, queued after 28), then closed-book and
   open-book TriviaQA at each size after the same SFT. One seed per size, and reading varied 23 vs 15 between two
   seeds before, so only a large gap counts until more seeds are run.
3. **Better querying.** Measured (query_study.py, RESULTS.md): BM25's top 3 holds an answer for 49.7% of TriviaQA and 37.7% of NQ, its top 20 for 66.1% and 60.4%, and rule-based rewording adds no more than reading further down; so choosing what to read (a results list and an `open` call) looks better than rewriting queries. Tried in two versions (sft-listpilot-v3, sft-listpilot2-v3): no more correct answers than three passages; the model's pick from the list is about BM25's top 1. Left: RL on the choice. Original note: the model rewrites the question as a query and can search again with what it found
   (multi-hop). A small dense retriever would find better passages than BM25, but borrows another model and must be
   stated plainly, like the vision encoder.

## Research ideas

The motivation: a decoder-only transformer attends over every earlier token for each new one (cached, but still O(n)
work per token and a hard context limit), has no representation of a plan for the whole answer until it writes
thinking tokens, and is trained only on the next token. Recursion addresses these, over tokens (a carried state
instead of attention) or over depth (refining a latent answer before writing it). The cost is the recall limit of a
fixed-size state, and speed on this GPU at our context lengths, where attention is only about 10% of forward FLOPs.

### Recurrent state and exact recall

Done so far (21a-b, 24 in RESULTS.md): at equal tokens the linear RNN is 0.029 BPB behind attention, and SQuAD recall
after a short SFT is attention 15.8%, hybrid (2 attention layers of 12) 11.6%, Gated DeltaNet 10.6%, linear RNN 8.1%.
Every architecture reads better with the question after the passages. The recurrent mixers train at 31-40k tok/s
against attention's 58k. The code (`mixer=recurrent|deltanet`, `attention_layers`, a generation cache) is in model.py.

1. **A large state with sparse updates (slot-routed DeltaNet).** Split each head's state into many memory matrices,
   and let a router pick the top 1-2 for each token to update, while reads draw on all of them (or the routed ones).
   Total state grows several times at about the same cost per token, which pushes back the recall limit of a fixed
   state without removing it. Built on the DeltaNet code. Compare with plain DeltaNet and attention at equal tokens,
   on BPB and SQuAD reading with both question orders. Related: Mixture-of-Memories (2025), and earlier Neural Turing
   Machines, DNCs and Sparse Access Memory. A per-entry variant (each token writes a few top-k entries of one large
   state, as in Sparse Access Memory) is the alternative; slots should win, since whole matrices map onto GPU
   matmuls and scattered entries don't, so it's a fallback only.
2. **A reread tool.** `>>> reread("phrase")` feeds back the earlier sentence containing the phrase, so the RNN can pull
   exact text into its state after it knows the question, the way search pulls in Wikipedia. Demonstrations come from
   SQuAD, where the answer's sentence is known. Recurrent models are known to recall much better when shown the context
   twice, so a targeted reread should help. With 1, this is the full alternative to attention: a recurrent state by
   default and exact lookup only when asked for.
3. **Bidirectional pretraining.** The full version of practical post-training item 5: pretrain with random
   prefix/continuation splits, prefix read in both directions. The prefix tokens get no next-token loss, so it learns
   less per GPU-hour.

### Planning beyond the next token

4. **Recurrent depth.** A shared middle block run a variable number of times, so the model refines a latent state
   about the answer before writing each token, without thinking tokens. Recurrent-depth models (Geiping et al., 2025)
   train with a random iteration count and scale it up at test time; HRM and TRM, recursive networks of a few million
   parameters, do well on Sudoku, mazes and ARC this way, though they aren't language models. Our looped layers lost in
   pretraining at a fixed loop count (07d, 07e), and 07d (trained at 2 passes) doesn't stretch: weighted BPB 1.380
   at 1 pass, 1.231 at 2, 1.270 at 3, 1.349 at 4, 1.539 at 6 (`training_runs/loop_check.py`). So the test is whether extra iterations at test time help math: SFT,
   then GSM8K and SVAMP at several iteration counts, and RL, where more computation per token might pay. Works with
   either mixer.

Multi-token prediction is the cheap version of this and sits with the speedrun ideas.

### Shelved

- **Encoder-decoder pretraining.** The decoder still cross-attends to every encoder position for each output token;
  decoding from a single context vector is the pre-2015 sequence-to-sequence design, whose bottleneck attention
  removed. What an encoder adds is bidirectional reading of the input, which post-training item 5 and research item 3 test more cheaply.
  Pretraining documents have no input/output split, and chat with tool output mid-answer blurs it.
- **Diffusion language models (LLaDA and others).** They generate and revise the whole answer in parallel, but need
  noticeably more training compute than autoregressive models to reach the same quality.

## Vision

Later, on the final base: a small VLM by the LLaVA recipe. A frozen pretrained encoder (SigLIP-B, about
90M parameters) with its image features computed once and pooled to about 64 tokens per image, a projector trained on
captions, then visual instruction SFT of projector and LM. Training an encoder from scratch is out of reach on one GPU;
SmolVLM-256M (a 93M encoder with a 135M LM) shows the size can caption and answer simple visual questions. Expect weak
OCR and counting. About 6-8 GPU-hours and 30-50 GB of images (ask before downloading). Evals: VQAv2, ScienceQA-IMG,
ChartQA. The borrowed encoder must be stated plainly, as TinyGSM's generated data is.

## Long-Run Plan (written before the first model)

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

## Post-Training Plan (written before the first model)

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
