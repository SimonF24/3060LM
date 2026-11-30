"""Net push per token string in one RL batch: plain GRPO, the wrong-only credit rule of rl-credit-nofence-l1, and the symmetric rule (RESULTS.md). Usage: python credit_balance.py"""
import sys, collections, numpy as np, torch

from rl import credit_weights, reply_logprobs, gsm8k_solutions, CREDIT_PROMPT, train_problems, reward
from chat import generate, prompt_ids, model_tokenizer
from evaluate import load_model
G, N = 16, 64
model = load_model("../training_runs/sft-vote-read-r1-v3/final.pt"); tok = model_tokenizer(model)
sol = gsm8k_solutions(); probs = train_problems()[1000:1000 + N]
torch.manual_seed(2)
prompts = [prompt_ids(tok, [{"role": "user", "content": q}]) for q, _ in probs for _ in range(G)]
replies = generate(model, prompts, 320, temperature=1.0, top_k=0, tokenizer=tok, details=True)
rew = np.array([reward(tok.decode(r["tokens"]), probs[i // G][1]) if r["ended"] else 0.0
                for i, r in enumerate(replies)]).reshape(N, G)
adv = (rew - rew.mean(1, keepdims=True)).flatten()
wrong = [i for i in range(N * G) if adv[i] != 0]  # all replies with signal
teach = {i: prompt_ids(tok, [{"role": "user", "content": CREDIT_PROMPT.format(
    question=probs[i // G][0], solution=sol[probs[i // G][0]])}]) for i in wrong}
p = reply_logprobs(model, [(prompts[i], replies[i]["tokens"]) for i in wrong])
q = reply_logprobs(model, [(teach[i], replies[i]["tokens"]) for i in wrong])
factors, factors_asym = {}, {}
for i, pp, qq in zip(wrong, p, q):
    t = replies[i]["tokens"]; cut = len(t)
    for j in range(len(t) - 1, -1, -1):
        if "####" in tok.decode(t[j:]): cut = j; break
    keep = np.array([j < cut and bool(replies[i]["sampled"][j]) and not any(m in tok.decode([t[j]]) for m in ("```", "<<"))
                     for j in range(len(t))])
    factors[i] = credit_weights(qq - pp, keep, 1.0, right=adv[i] > 0)
    factors_asym[i] = credit_weights(qq - pp, keep, 1.0) if adv[i] < 0 else np.ones(len(t))
OPS = {"+", "-", "*", "/", "(", ")", "=", "%", "**", "//", "*(", "/(", "+(", "-("}
def kind(s):
    s = s.strip()
    if s.replace(".", "").isdigit(): return "digits"
    if s in OPS: return "operators"
    return "other (names, keywords, newlines, punctuation)"
plain, credit, asym, count = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
inboth = collections.defaultdict(set)
for i, r in enumerate(replies):
    if adv[i] == 0: continue
    for j, (x, s) in enumerate(zip(r["tokens"], r["sampled"])):
        if not s: continue
        piece = tok.decode([x])
        plain[piece] += adv[i]
        credit[piece] += adv[i] * factors[i][j]
        asym[piece] += adv[i] * factors_asym[i][j]
        count[piece] += 1
        inboth[piece].add(adv[i] > 0)
n_tok = sum(count.values())
sig = int((rew.std(1) > 0).sum())
print(f"{N} problems x {G}: {sig} groups with signal, {len(wrong)} replies scored, {n_tok} trained tokens")
print("\nNet push by token kind (sum of per-token advantages; negative = pushed down), per 1000 trained tokens:")
for k in sorted({kind(s) for s in count}):
    ss = [s for s in count if kind(s) == k]
    print(f"  {k:48} plain {1000*sum(plain[s] for s in ss)/n_tok:+7.2f}   wrong-only {1000*sum(asym[s] for s in ss)/n_tok:+7.2f}   symmetric {1000*sum(credit[s] for s in ss)/n_tok:+7.2f}   ({sum(count[s] for s in ss)} tokens)")
common = [s for s in count if count[s] >= 150 and inboth[s] == {True, False}]
print("\nCommon tokens (>=150 uses, in right and wrong replies): net push per use")
rows = sorted(common, key=lambda s: asym[s] / count[s])
for s in rows[:15] + ["..."] + rows[-5:]:
    if s == "...": print("  ..."); continue
    print(f"  {s!r:16} plain {plain[s]/count[s]:+.4f}   wrong-only {asym[s]/count[s]:+.4f}   symmetric {credit[s]/count[s]:+.4f}   n={count[s]}")
sym_rows = sorted(common, key=lambda s: credit[s] / count[s])
print("\nMost pushed down / up under the symmetric rule:")
for s in sym_rows[:6] + ["..."] + sym_rows[-6:]:
    if s == "...": print("  ..."); continue
    print(f"  {s!r:16} plain {plain[s]/count[s]:+.4f}   symmetric {credit[s]/count[s]:+.4f}   n={count[s]}")

# Is a token's low delta mistake-specific (lower in wrong replies) or a bias (low in right replies too)?
zs = collections.defaultdict(lambda: ([], []))
for i, pp, qq in zip(wrong, p, q):
    t = replies[i]["tokens"]; d = qq - pp
    keep = np.array([bool(replies[i]["sampled"][j]) and not any(m in tok.decode([t[j]]) for m in ("```", "<<", "####"))
                     for j in range(len(t))])
    if keep.sum() < 3 or d[keep].std() < 1e-6: continue
    z = (d - d[keep].mean()) / d[keep].std()
    for j in np.where(keep)[0]:
        zs[tok.decode([t[j]])][0 if adv[i] > 0 else 1].append(z[j])
print("\nMean standardized delta (z) per token, right replies vs wrong replies:")
for s in [" /", " (", " *", " -", " +", " result", " return", "2", "0"]:
    r, w = zs[s]
    print(f"  {s!r:10} right {np.mean(r):+.2f} (n={len(r)})   wrong {np.mean(w):+.2f} (n={len(w)})")
