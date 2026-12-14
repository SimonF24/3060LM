"""Configuration of 3060LM, a small language model trained on one RTX 3060."""
from transformers import PretrainedConfig


class LM3060Config(PretrainedConfig):
    model_type = "lm3060"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=32768, hidden_size=640, intermediate_size=1792, num_hidden_layers=16,
                 num_attention_heads=10, max_position_embeddings=1024, rope_base=10000.0, use_cache=True,
                 bos_token_id=0, pad_token_id=1, eos_token_id=3, tie_word_embeddings=True, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.rope_base = rope_base
        self.use_cache = use_cache
        super().__init__(bos_token_id=bos_token_id, pad_token_id=pad_token_id, eos_token_id=eos_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
