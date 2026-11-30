"""Net push per token string in one RL batch: plain GRPO, the wrong-only credit rule of rl-credit-nofence-l1, and the symmetric rule (RESULTS.md). Usage: python credit_balance.py"""
import sys, collections, numpy as np, torch

from rl import credit_weights, reply_logprobs, gsm8k_solutions, CREDIT_PROMPT, CODE_PROMPT, train_problems, reward
from chat import generate, prompt_ids, model_tokenizer
from evaluate import load_model
G, N = 16, 64
model = load_model("../training_runs/sft-vote-read-r1-v3/final.pt"); tok = model_tokenizer(model)
if "--code" in sys.argv:  # a teacher prompt that says the reply will be Python
    CREDIT_PROMPT = CODE_PROMPT
print("teacher prompt:", repr(CREDIT_PROMPT))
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

# Per-token baseline: subtract each token string's mean delta in right replies (fallback: all replies; 0 if rare),
# then apply the rules again. Also: does the debiased signal still point at mistakes?
from credit_study import numbers
deltas = {i: qq - pp for i, pp, qq in zip(wrong, p, q)}
by_tok = collections.defaultdict(lambda: ([], []))
for i, d in deltas.items():
    for j, x in enumerate(replies[i]["tokens"]):
        if replies[i]["sampled"][j]:
            by_tok[x][0 if adv[i] > 0 else 1].append(d[j])
def baseline(x):
    r, w = by_tok[x]
    if len(r) >= 5: return float(np.mean(r))
    if len(r) + len(w) >= 5: return float(np.mean(r + w))
    return 0.0
base = {x: baseline(x) for x in by_tok}
rules = {"wrong-only": {}, "symmetric": {}, "wrong-only, debiased": {}, "symmetric, debiased": {}}
hits = collections.defaultdict(list); chance = []
for i, d in deltas.items():
    t = replies[i]["tokens"]; cut = len(t)
    for j in range(len(t) - 1, -1, -1):
        if "####" in tok.decode(t[j:]): cut = j; break
    keep = np.array([j < cut and bool(replies[i]["sampled"][j]) and not any(m in tok.decode([t[j]]) for m in ("```", "<<"))
                     for j in range(len(t))])
    dd = d - np.array([base.get(x, 0.0) for x in t])
    rules["wrong-only"][i] = credit_weights(d, keep, 1.0) if adv[i] < 0 else np.ones(len(t))
    rules["symmetric"][i] = credit_weights(d, keep, 1.0, right=adv[i] > 0)
    rules["wrong-only, debiased"][i] = credit_weights(dd, keep, 1.0) if adv[i] < 0 else np.ones(len(t))
    rules["symmetric, debiased"][i] = credit_weights(dd, keep, 1.0, right=adv[i] > 0)
    if adv[i] < 0 and keep.sum() >= 3:
        qn, _ = probs[i // G]
        known = numbers(qn) | numbers(sol[qn])
        pieces = [tok.decode([x]) for x in t]
        foreign = np.zeros(len(t), bool); j = 0
        while j < len(t):
            if pieces[j].strip().isdigit():
                s0 = j
                while j < len(t) and (pieces[j].strip().isdigit() or pieces[j] in (".", ",")): j += 1
                v = "".join(pieces[s0:j]).strip().replace(",", "").rstrip(".").lstrip("0") or "0"
                foreign[s0:j] = v not in known
            else: j += 1
        if (keep & foreign).any():
            for name, src in [("raw", d), ("debiased", dd)]:
                hits[name].append(foreign[int(np.argmin(np.where(keep, src, np.inf)))])
            chance.append((keep & foreign).sum() / keep.sum())
print(f"\nPer-token baseline from right replies ({sum(len(v[0]) >= 5 for v in by_tok.values())} token types with >= 5 right uses)")
print(f"Wrong reply's most-blamed token is an unfamiliar number: raw {np.mean(hits['raw']):.1%}, debiased "
      f"{np.mean(hits['debiased']):.1%}, chance {np.mean(chance):.1%} (n={len(chance)})")
net = {name: collections.Counter() for name in rules}
for i, r in enumerate(replies):
    if adv[i] == 0: continue
    for j, (x, s) in enumerate(zip(r["tokens"], r["sampled"])):
        if s:
            for name in rules: net[name][tok.decode([x])] += adv[i] * rules[name][i][j]
print("Net push per use:            plain     " + "   ".join(f"{n:>20}" for n in rules))
for s in [" (", " /", " *", " -", " +", " result", " return", "."]:
    print(f"  {s!r:12}             {plain[s]/count[s]:+.4f}   " + "   ".join(f"{net[n][s]/count[s]:+20.4f}" for n in rules))
for name in rules:
    vals = [abs(net[name][s] - plain[s]) / count[s] for s in common]
    print(f"  mean |change from plain| over {len(common)} common tokens, {name}: {np.mean(vals):.4f}; worst "
          f"{max(common, key=lambda s: abs(net[name][s] - plain[s]) / count[s])!r}")
for k in sorted({kind(s) for s in count}):
    ss = [s for s in count if kind(s) == k]
    print(f"  {k:48} plain {1000*sum(plain[s] for s in ss)/n_tok:+6.2f}  " +
          "  ".join(f"{n} {1000*sum(net[n][s] for s in ss)/n_tok:+6.2f}" for n in rules))
