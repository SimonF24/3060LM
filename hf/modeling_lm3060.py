"""
3060LM for transformers: a decoder-only transformer with RoPE, RMSNorm on queries and keys, ReLU² MLPs, and a free value
residual (each later layer's attention values are a learned per-head mix of its own and the first layer's). The output
head is the token embedding. Inference matches 3060lm/model.py in the training repo, which has the training code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_lm3060 import LM3060Config


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class LM3060Block(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        d, self.heads, self.layer = config.hidden_size, config.num_attention_heads, layer
        self.head_dim = d // self.heads
        self.attention_prenorm, self.mlp_prenorm = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.attention_out_proj = nn.Linear(d, d, bias=False)
        if layer > 0:
            self.value_own = nn.Parameter(torch.full((self.heads,), 0.5))
            self.value_first = nn.Parameter(torch.full((self.heads,), 0.5))
        self.mlp_expand = nn.Linear(d, config.intermediate_size, bias=False)
        self.mlp_contract = nn.Linear(config.intermediate_size, d, bias=False)

    def forward(self, x, cos, sin, mask, first_values, cache):
        batch, length, d = x.shape
        h = self.attention_prenorm(x)
        q, k, v = (p(h).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        if self.layer == 0:
            first_values = v
        else:
            v = self.value_own.view(1, -1, 1, 1) * v + self.value_first.view(1, -1, 1, 1) * first_values
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.attention_out_proj(out.transpose(1, 2).reshape(batch, length, d))
        x = x + self.mlp_contract(F.relu(self.mlp_expand(self.mlp_prenorm(x))) ** 2)
        return x, first_values


class LM3060ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = LM3060Config
    _no_split_modules = ["LM3060Block"]
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.transformer_layers = nn.ModuleList([LM3060Block(config, i) for i in range(config.num_hidden_layers)])
        self.vocab_prenorm = nn.RMSNorm(config.hidden_size)
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = x.shape
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        cache = past_key_values if use_cache else None
        past = cache.get_seq_length() if cache is not None else 0
        if past + length > self.config.max_position_embeddings:
            raise ValueError(f"the model handles at most {self.config.max_position_embeddings} tokens, got {past + length}")

        # Boolean mask, True where a token may attend: itself and earlier tokens, without padding
        mask = torch.ones(length, past + length, dtype=torch.bool, device=x.device).tril(past)[None, None]
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                raise ValueError("attention_mask must have shape (batch, tokens)")
            attention_mask = attention_mask.to(x.device).bool()
            mask = mask & attention_mask[:, None, None, :]
            # A padding token would otherwise attend to nothing, which gives NaN
            mask = mask | torch.eye(length, past + length, dtype=torch.bool, device=x.device).roll(past, 1)[None, None]
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -length:]
            else:
                position_ids = torch.arange(past, past + length, device=x.device)[None]

        head_dim = self.config.hidden_size // self.config.num_attention_heads
        freqs = self.config.rope_base ** (-torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
        angles = position_ids[:, None, :, None].float() * freqs
        angles = torch.cat([angles, angles], dim=-1)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        first_values = None
        for layer in self.transformer_layers:
            x, first_values = layer(x, cos, sin, mask, first_values, cache)
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep else (
            slice(None) if isinstance(logits_to_keep, int) else logits_to_keep)
        logits = F.linear(self.vocab_prenorm(x[:, keep]), self.token_embedding.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=cache)
