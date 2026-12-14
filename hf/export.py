"""
Builds the Hugging Face release of a chat checkpoint: safetensors weights, config, tokenizer with the chat format, the
model code, the Python tool, an example and the model card. Nothing is uploaded.

    python hf/export.py training_runs/rl-vote-read-r1-v4/final.pt training_runs/hf-export/3060LM-84M
"""
import shutil
import sys
from pathlib import Path

import torch
from transformers import GenerationConfig, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from hf.configuration_lm3060 import LM3060Config
from hf.modeling_lm3060 import LM3060ForCausalLM

# <|endoftext|>, then each message as <|role|> text <|im_end|>, as in chat.prompt_ids
CHAT_TEMPLATE = ("<|endoftext|>{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|im_end|>' }}{% endfor %}"
                 "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}")


def main():
    checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    c, weights = saved["model_config"], dict(saved["model"])
    # The release code covers only this architecture, so anything else in the checkpoint's config is an error
    on = {k for k, v in c.items() if v not in (None, False, 0, 0.0, [])}
    plain = {"vocab_size", "model_dim", "num_layers", "num_heads", "num_kv_heads", "rope_base", "head_dim", "max_seq_len",
             "qk_norm", "tie_embeddings", "activation", "moe_top_k", "free_value_residual", "num_loops", "tokenizer", "mixer"}
    assert on <= plain, f"not supported by the release code: {on - plain}"
    assert (c["activation"], c["mixer"], c["num_loops"], c["num_kv_heads"]) == ("relu2", "attention", 1, c["num_heads"])
    assert c["qk_norm"] and c["tie_embeddings"] and c["free_value_residual"]

    head = weights.pop("vocab_projection.weight")
    assert torch.equal(head, weights["token_embedding.weight"])
    config = LM3060Config(vocab_size=c["vocab_size"], hidden_size=c["model_dim"], num_hidden_layers=c["num_layers"],
                          intermediate_size=weights["transformer_layers.0.mlp_expand.weight"].shape[0],
                          num_attention_heads=c["num_heads"], max_position_embeddings=c["max_seq_len"],
                          rope_base=c["rope_base"])
    LM3060Config.register_for_auto_class()
    LM3060ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    model = LM3060ForCausalLM(config)
    model.load_state_dict(weights, strict=True)
    model.generation_config = GenerationConfig(bos_token_id=0, pad_token_id=1, eos_token_id=3, do_sample=False)
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out)

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(ROOT / c["tokenizer"]), bos_token="<|endoftext|>",
                                        eos_token="<|im_end|>", pad_token="<pad>", padding_side="left",
                                        model_max_length=c["max_seq_len"], clean_up_tokenization_spaces=False)
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(out)
    shutil.copy(ROOT / "3060lm/pytool.py", out / "python_tool.py")
    shutil.copy(HERE / "example.py", out / "example.py")
    shutil.copy(HERE / "MODEL_CARD.md", out / "README.md")
    for f in sorted(out.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.2f} MB  {f.name}")


if __name__ == "__main__":
    main()
