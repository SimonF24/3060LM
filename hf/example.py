"""
Chat with 3060LM, running the Python it writes. The math scores depend on this tool: the model writes a function and a
call, and the tool's result is fed back to it. Needs Linux, transformers and torch, and python_tool.py beside this file.

    python example.py "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total?"
"""
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_tool import PythonTool

PYTHON_CALL = re.compile(r"```python\n((?:(?!```python\n).)*)```\n>>> ([A-Za-z_]\w*)\(\)\n$", re.S)
SEARCH_CALL = re.compile(r'>>> search\("[^"\n]*"\)\n$')
run_python = PythonTool()


class ToolCall(StoppingCriteria):
    """Stops generation when the reply so far ends with a tool call."""
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer, self.prompt_length = tokenizer, prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_length:])
        stop = text.endswith(")\n") and bool(PYTHON_CALL.search(text) or SEARCH_CALL.search(text))
        return torch.tensor([stop], device=input_ids.device)


def reply(model, tokenizer, messages, max_new_tokens=320, **generate_args):
    """
    The assistant's reply to a list of chat messages, with Python results included. A reply that asks for a search stops
    at the search call: without real results, the model makes some up.
    """
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    start, written = ids.shape[1], 0
    limit = model.config.max_position_embeddings
    while written < max_new_tokens and ids.shape[1] < limit:
        out = model.generate(ids, attention_mask=torch.ones_like(ids), **{"do_sample": False, **generate_args},
                             max_new_tokens=min(max_new_tokens - written, limit - ids.shape[1]),
                             stopping_criteria=StoppingCriteriaList([ToolCall(tokenizer, start)]))
        written += out.shape[1] - ids.shape[1]
        ids = out
        if ids[0, -1] == tokenizer.eos_token_id:
            break
        text = tokenizer.decode(ids[0, start:])
        if call := PYTHON_CALL.search(text):
            result = run_python(call.group(1), call.group(2)) + "\n"
        else:  # a search call, whose Wikipedia index isn't included (see the model card), or the length limit
            break
        result_ids = tokenizer(result, return_tensors="pt", add_special_tokens=False).input_ids.to(ids.device)
        ids = torch.cat([ids, result_ids], dim=1)
    return tokenizer.decode(ids[0, start:], skip_special_tokens=True)


if __name__ == "__main__":
    path = str(Path(__file__).resolve().parent)  # this folder holds the weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    question = " ".join(sys.argv[1:]) or "James runs 3 sprints 3 times a week. Each sprint is 60 meters. How many meters a week?"
    answer = reply(model, tokenizer, [{"role": "user", "content": question}])
    print(answer)
    if SEARCH_CALL.search(answer):
        print("[The model asked to search Wikipedia. The search index isn't part of this release; see the model card.]")
