---
license: cc-by-nc-4.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- custom_code
- math
- tool-use
datasets:
- HuggingFaceFW/fineweb-edu
- karpathy/climbmix-400b-shuffle
- HuggingFaceTB/finemath
- Avelina/python-edu-cleaned
- TinyGSM/TinyGSM
- HuggingFaceTB/smol-smoltalk
- rajpurkar/squad
- mandarjoshi/trivia_qa
- google-research-datasets/nq_open
- openai/gsm8k
---

# 3060LM-84M

An 84M-parameter chat model trained from scratch on one home desktop GPU, an NVIDIA RTX 3060 (12 GB): 24 hours of
pretraining and 19.5 hours of post-training. It solves grade-school math problems by writing Python that a tool runs.

It's a research and learning project, not a general assistant. The training code, experiment log and failed ideas are at
[github.com/SimonF24/3060LM](https://github.com/SimonF24/3060LM).

## Results

| Benchmark | Score |
|---|---:|
| GSM8K test (1,319 problems), with the Python tool | 44.1% |
| SVAMP (1,000 problems, never trained on), with the Python tool | 59.0% |
| TriviaQA with Wikipedia search: right / wrong / "I don't know" | 12.5 / 6.3 / 81.2% |
| HumanEval / MBPP, first try | 6.1 / 5.0% |

These are greedy replies scored by the training repo's code. Standard errors are about 1.4 points on GSM8K and 1.6 on
SVAMP.

## Use

The math scores depend on the Python tool, so start with `example.py`, which runs it (Linux only):

```bash
pip install torch transformers huggingface_hub
hf download frasersimon/3060LM-84M --local-dir 3060LM-84M
python 3060LM-84M/example.py "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?"
```

````
```python
def solution():
    blue_fiber = 2
    white_fiber = blue_fiber / 2
    total_fiber = blue_fiber + white_fiber
    result = total_fiber
    return result
```
>>> solution()
3
#### 3
````

To load only the model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("frasersimon/3060LM-84M", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("frasersimon/3060LM-84M", trust_remote_code=True)
```

`trust_remote_code` is needed because the architecture isn't built into transformers; the code is in
`modeling_lm3060.py`. With plain `generate`, the model writes the tool's output itself, so its answers are unreliable.

**The Python tool** runs model-written code. It allows only simple computation, in a separate process with time and
memory limits. That guards against accidents, and it isn't a hardened sandbox.

**Search isn't included.** For factual questions the model writes `>>> search("...")` and expects three passages from a
21M-passage Wikipedia index, which the training repo has the commands to build. `example.py` stops at the search call,
because without real results the model invents some.

## Limitations

- **Narrow math:** it handles short word problems and gets more than half of GSM8K wrong. Harder math wasn't tested.
- **Little knowledge:** with search, it declines most factual questions, often when the answer is in front of it.
- **Chat is barely evaluated.** Expect weak and sometimes false replies outside math.
- **No safety training.** It can produce harmful, biased or untrue text. Don't use it for decisions that matter.
- **English only, 1,024 tokens** for the prompt and reply together.
- **Scores may be a little optimistic:** recipes were compared on the GSM8K test set, SVAMP and TriviaQA's validation
  set during development.

## Training

- **Architecture:** a decoder-only transformer with 16 layers, 640 dimensions and 10 heads, using RoPE, RMSNorm on
  queries and keys, ReLU² MLPs, and the first layer's attention values mixed into later layers.
- **Pretraining:** 2.9B tokens of FineWeb-Edu, ClimbMix, FineMath and educational Python, with TinyGSM math problems
  added from 60% of the run.
- **Post-training:** supervised fine-tuning on chat, math, reading and search examples; abstention training on questions
  the model itself got wrong; and reinforcement learning on GSM8K's training split.
- **TinyGSM**, synthetic math problems with Python solutions written by GPT-3.5, is the main source of the math ability.
  Problems sharing a 10-word sequence with the GSM8K test set or SVAMP were removed.

Most of the code was written and run with Claude Code, starting from a hand-written pipeline.

## License

The weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use.
The code files here are MIT, as in the training repo.

The non-commercial license is a cautious choice based on the training data, whose listed licenses are:

| Training data | Used for | Listed license |
|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | pretraining | ODC-BY |
| [ClimbMix, reshuffled copy](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) | pretraining | MIT, but [NVIDIA's original](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix) is CC BY-NC 4.0 |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | pretraining | ODC-BY |
| [python-edu](https://huggingface.co/datasets/Avelina/python-edu-cleaned) | pretraining | ODC-BY |
| [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM) | pretraining, fine-tuning | MIT; written with GPT-3.5, so OpenAI's terms may also apply |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | pretraining, fine-tuning | Apache 2.0 |
| [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | pretraining, fine-tuning | CC BY-SA 4.0 |
| [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | fine-tuning | unknown |
| [Natural Questions (open)](https://huggingface.co/datasets/google-research-datasets/nq_open) | fine-tuning | CC BY-SA 3.0 |
| [Wikipedia passages from DPR](https://github.com/facebookresearch/DPR) | fine-tuning (search results) | CC BY-NC 4.0 (DPR); Wikipedia's text is CC BY-SA |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | reinforcement learning, fine-tuning | MIT |

Whether dataset licenses carry over to model weights is legally unsettled, and these licenses don't all agree with each
other. If that matters for your use, check the sources yourself.
