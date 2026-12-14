"""
Checks a release built by hf/export.py against the training repo's own code: prompts, logits (full, cached, padded) and
greedy GSM8K replies with the Python tool.

    python hf/check.py training_runs/rl-vote-read-r1-v4/final.pt training_runs/hf-export/3060LM-84M [problems=200]
"""
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
checkpoint, release = sys.argv[1], str(Path(sys.argv[2]).resolve())
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 200
sys.path[:0] = [str(ROOT / "3060lm"), release]
from chat import extract_number, generate, gsm8k_problems, model_tokenizer, prompt_ids
from evaluate import load_model
from example import reply

ours, theirs = load_model(checkpoint), AutoModelForCausalLM.from_pretrained(release, trust_remote_code=True).cuda().eval()
tok, hf_tok = model_tokenizer(ours), AutoTokenizer.from_pretrained(release, trust_remote_code=True)
problems = gsm8k_problems()[:limit]
chats = [[{"role": "user", "content": q}] for q, _ in problems]

for chat in chats + [[{"role": "system", "content": "Be brief."}, *chats[0], {"role": "assistant", "content": "#### 18"}, *chats[1]]]:
    text = hf_tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    assert hf_tok(text, add_special_tokens=False).input_ids == prompt_ids(tok, chat)
print("prompts: identical token ids")

with torch.no_grad():
    worst = 0
    for chat in chats[:20]:
        ids = torch.tensor([prompt_ids(tok, chat)]).cuda()
        a, b = ours(ids).float(), theirs(ids).logits.float()
        worst = max(worst, (a - b).abs().max().item())
        cut = ids.shape[1] // 2
        first = theirs(ids[:, :cut], use_cache=True)
        c = theirs(ids[:, cut:], past_key_values=first.past_key_values, use_cache=True).logits.float()
        worst_cache = (b[:, cut:] - c).abs().max().item()
        padded = torch.cat([torch.full((1, 7), 1).cuda(), ids], 1)
        d = theirs(padded, attention_mask=(torch.arange(padded.shape[1])[None] >= 7).long().cuda()).logits.float()[:, 7:]
        worst_pad = (b - d).abs().max().item()
        assert worst < 1e-2 and worst_cache < 1e-2 and worst_pad < 1e-2, (worst, worst_cache, worst_pad)
    print(f"logits, float32: largest difference {worst:.1e}; cached {worst_cache:.1e}; left-padded {worst_pad:.1e}")

def right(text, gold):
    n = extract_number(text)
    return n is not None and math.isclose(float(n), gold, abs_tol=1e-4)

t0 = time.time()
released = [reply(theirs, hf_tok, chat) for chat in chats]
minutes = (time.time() - t0) / 60
original = [tok.decode(r) for r in generate(ours, [prompt_ids(tok, c) for c in chats], 320, tokenizer=tok)]
n = len(problems)
print(f"GSM8K, first {n}: release {sum(right(r, g) for r, (_, g) in zip(released, problems)) / n:.1%}, "
      f"training repo {sum(right(r, g) for r, (_, g) in zip(original, problems)) / n:.1%}, "
      f"same reply {sum(a == b for a, b in zip(released, original)) / n:.1%} ({minutes:.1f} min)")
