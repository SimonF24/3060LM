"""
The language model: a decoder-only transformer (RoPE, QK-norm, RMSNorm, ReLU² or SwiGLU MLPs, value residuals), the
recurrent and mixture-of-experts variants that were tested against it, and the key/value cache for generation.
"""
from dataclasses import dataclass, field
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# We use a standard decoder only Transformer++ architecture (as coined in https://arxiv.org/pdf/2312.00752,
# described in section 4.2.1) i.e. use rotary embeddings, SwiGLU activations, RMSNorm instead of LayerNorm,
# no bias, and higher learning rates

@dataclass
class TransformerConfig:
    vocab_size: int = 32_768  # matches tokenizer/stem32k.json
    model_dim: int = 512 # dimension of the token embeddings and the model's hidden states
    num_layers: int = 12 # number of transformer layers/blocks
    num_heads: int = 8 # number of attention heads in each multi-head attention mechanism
    num_kv_heads: int = 0 # number of key/value heads for grouped-query attention, 0 means num_heads (standard MHA)
    # num_heads must divide model_dim evenly, so that each head has an integer dimension
    # (head_dim = model_dim // num_heads)
    dropout: float = 0.0 # dropout rate for regularization, following LLaMA, we set this to 0.0
    rope_base: float = 10000.0 # base for the rotary positional embeddings
    head_dim: int = field(init=False) # dimension of each attention head
    # computed as model_dim // num_heads in __post_init__
    max_seq_len: int = 2048 # maximum sequence length for the model, used for positional embeddings
    qk_norm: bool = False # RMSNorm each head's queries and keys, which bounds the attention logits
    zero_init_residual: bool = False # zero-init the residual-writing projections so each block starts as the identity
    tie_embeddings: bool = True # share weights between the token embedding and the output vocab projection
    activation: str = "swiglu" # "swiglu", or "relu2", which drops the gate matrix and squares a ReLU
    mlp_dim: int = 0 # hidden dimension of the MLP, 0 means the default rounding of 8/3 * model_dim
    # Mixture of experts in place of each MLP (ReLU² only): moe_experts experts of hidden size mlp hidden * top_k /
    # experts, so each token's active compute matches the dense MLP; a linear router picks moe_top_k per token
    # (softmax weights renormalized over the chosen), and torch._grouped_mm runs every expert in one kernel
    moe_experts: int = 0
    # Prefix-LM attention for tokens the model doesn't write (prompts, tool output): within each such contiguous span,
    # tokens attend in both directions; everything else stays causal. Set by SFT --bidirectional_prompt; generation then
    # runs without the cache so every span is re-read whole (chat.generate)
    bidirectional_prompt: bool = False
    # The search tool's format the model was trained with: False, three whole passages; True, a list of titles and
    # snippets plus open(k) (search.search_list_tool). Set by SFT --search_list; read by chat.generate
    search_list: bool = False
    moe_top_k: int = 2
    embed_dim: int = 0 # if > 0 and < model_dim, factorize the embedding and output head through this dimension
    logit_softcap: float = 0.0 # if > 0, smoothly limit logits to +/- this value with a tanh
    bigram_rows: int = 0 # if > 0, add a zero-initialized embedding of the hashed (previous, current) token pair
    embed_skip: bool = False # add the token embedding back in before every block, with a learned scale starting at 0
    value_residual: bool = False # mix the first layer's attention values into every later layer's, with a learned weight
    # Dense value residual: every later layer's values are a learned per-head mix of its own and every earlier layer's
    # values (starting as value_residual: half its own, half the first layer's); replaces value_residual
    dense_value_residual: bool = False
    # Free value residual: values = a * own + b * first layer's, a and b learned per head and unconstrained (starting at
    # 0.5 each, as value_residual); the dense version learned b > 1 in deep layers, which value_residual's a + b = 1 forbids
    free_value_residual: bool = False
    # With free_value_residual: both weights also get a per-position term from the layer's normed input (a zero-initialized
    # linear map to two numbers per head), MUDD's input-dependent weights restricted to the first layer's values
    dynamic_value_residual: bool = False
    # Weight sharing: layers[loop_start:loop_end] run num_loops times in a row
    loop_start: int = 0
    loop_end: int = 0
    num_loops: int = 1
    # "attention"; "recurrent", a linear RNN in place of attention (see recurrent_mix); or "deltanet", a Gated DeltaNet
    # (see recurrent_steps). The recurrent mixers keep attention in attention_layers
    tokenizer: str = "tokenizer/stem32k.json"  # the tokenizer the model was trained with, relative to the repo root
    mixer: str = "attention"
    attention_layers: list = field(default_factory=list)
    # Parallel block (GPT-J, PaLM): attention and MLP both read one RMSNorm of the block's input and their outputs are
    # summed into the residual; the q, k, v and MLP input projections run as one matmul (separate matrices for Muon)
    parallel_block: bool = False
    
    def __post_init__(self):
        if self.model_dim % self.num_heads != 0:
            raise ValueError(f"model_dim ({self.model_dim}) must be divisible by num_heads ({self.num_heads})")
        self.head_dim = self.model_dim // self.num_heads
        if self.num_kv_heads == 0:
            self.num_kv_heads = self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_kv_heads ({self.num_kv_heads}) must divide num_heads ({self.num_heads})")
    

def block_ids(written: torch.Tensor) -> torch.Tensor:
    """(batch, seq) ids of the contiguous spans of tokens the model doesn't write (written == 0), 1, 2, ... per row, and 0
    for written tokens: the bidirectional blocks of a prefix-LM mask."""
    untrained = written == 0
    starts = untrained & F.pad(~untrained[:, :-1], (1, 0), value=True)
    return starts.long().cumsum(1) * untrained


def prefix_mask(blocks: torch.Tensor) -> torch.Tensor:
    """(batch, 1, seq, seq) attention mask: causal, plus every pair of tokens in the same block."""
    t = blocks.size(1)
    causal = torch.ones(t, t, dtype=torch.bool, device=blocks.device).tril()
    same = (blocks[:, :, None] == blocks[:, None, :]) & (blocks[:, :, None] > 0)
    return (causal | same).unsqueeze(1)


class KVCache:
    """
    Keys and values of the tokens seen so far, so generation only runs the newest token through the model. Each row
    of the batch has its own positions, so rows can hold sequences of different lengths. The buffers are allocated
    once, so a decode step can be captured as a CUDA graph.
    """
    def __init__(self, keys: list, values: list, states: list | None = None, convs: list | None = None):
        # Per layer application: attention layers have keys and values (batch, kv_heads, max_len, head_dim) and None
        # for the rest; recurrent layers have a state (batch, heads, head_dim, head_dim) in float32 and the last 3
        # inputs to their short convolution (batch, 3, 3 * model_dim), and None keys and values
        self.keys, self.values = keys, values
        self.states = states or [None] * len(keys)
        self.convs = convs or [None] * len(keys)
        self.positions = self.mask = self.lengths = None

    def row(self, j: int) -> "KVCache":
        """A view of row j: writes through it land in this cache."""
        view = lambda xs: [x[j:j + 1] if x is not None else None for x in xs]
        return KVCache(view(self.keys), view(self.values), view(self.states), view(self.convs))
        self.used = 0

    def start(self, positions: torch.Tensor, used: int | None = None, lengths: torch.Tensor | None = None):
        """
        Sets the positions (batch, seq_len) of the tokens in the next forward pass. Attention covers the first used
        cache entries, which must include every position; passing it avoids a GPU sync, as CUDA graphs require.
        """
        self.positions = positions
        # Optional (batch,) prompt lengths for a right-padded prefill: recurrent layers pass their state unchanged
        # through the padding, so each row ends with the state after its own last token. Set for this pass only
        self.lengths = lengths
        self.used = used if used is not None else int(positions.max()) + 1
        # Each token attends to the cache entries at or before its own position
        keys = torch.arange(self.used, device=positions.device)
        self.mask = (keys <= positions[..., None]).unsqueeze(1)  # (batch, 1, seq_len, used)

    def write(self, slot: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stores this pass's keys and values at their positions and returns the first used entries."""
        index = self.positions[:, None, :, None].expand_as(k)
        self.keys[slot].scatter_(2, index, k.to(self.keys[slot].dtype))
        self.values[slot].scatter_(2, index, v.to(self.values[slot].dtype))
        return self.keys[slot][:, :, :self.used], self.values[slot][:, :, :self.used]


RECURRENT_CHUNK = 64
try:  # flash-linear-attention's Triton kernels: the same recurrences, recurrent_mix's about 3.6x faster
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.simple_gla import chunk_simple_gla
except ImportError:
    chunk_gated_delta_rule = chunk_simple_gla = None


def recurrent_steps(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_decay: torch.Tensor,
                    beta: torch.Tensor | None, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The recurrences one token at a time from a given state (batch, heads, head_dim, head_dim), for generation steps
    and as the reference on the CPU. Without beta, S_t = a_t S_{t-1} + k_t^T v_t (recurrent_mix). With beta, the
    Gated DeltaNet rule: decay, then move the value stored under k_t toward v_t by beta_t,
    S_t = a_t S_{t-1} + beta_t k_t^T (v_t - k_t a_t S_{t-1}), which overwrites old associations instead of piling on.
    The output is q_t S_t. Returns the outputs and the final state.
    """
    outs = []
    for t in range(q.size(2)):
        state = state * log_decay[:, :, t].float().exp()[..., None, None]
        kt, vt = k[:, :, t].float(), v[:, :, t].float()
        if beta is not None:
            vt = (vt - (kt[..., None, :] @ state).squeeze(-2)) * beta[:, :, t, None].float()
        state = state + kt[..., :, None] * vt[..., None, :]
        outs.append((q[:, :, t].float()[..., None, :] @ state).squeeze(-2))
    return torch.stack(outs, dim=2).to(q.dtype), state


def recurrent_chunked(q, k, v, log_decay, beta, state=None):
    """
    Many tokens at once, with fla's kernels on the GPU (recurrent_mix or recurrent_steps otherwise), from an optional
    starting state. Returns the outputs and the final state (None when no starting state was given).
    """
    if q.is_cuda and (chunk_gated_delta_rule if beta is not None else chunk_simple_gla) is not None:
        t = lambda x: x.transpose(1, 2)
        k, v = k.to(q.dtype), v.to(q.dtype)  # the kernels need one dtype (the value-residual mix can promote v)
        args = dict(scale=1.0, initial_state=state, output_final_state=state is not None)
        if beta is None:
            out, final = chunk_simple_gla(t(q), t(k), t(v), g=t(log_decay.float()), **args)
        else:
            out, final = chunk_gated_delta_rule(t(q), t(k), t(v), g=t(log_decay.float()), beta=t(beta.float()), **args)
        return t(out), final
    if beta is None and state is None:
        return recurrent_mix(q, k, v, log_decay), None
    b, h, _, d = q.shape
    out, final = recurrent_steps(q, k, v, log_decay, beta,
                                 state if state is not None else q.new_zeros(b, h, d, d, dtype=torch.float32))
    return out, final if state is not None else None


def recurrent_mix(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_decay: torch.Tensor) -> torch.Tensor:
    """
    A linear RNN with a per-head, per-token decay (Mamba-2's form): the state S_t = a_t S_{t-1} + k_t^T v_t is a
    head_dim x head_dim matrix, and the output is q_t S_t. q, k, v are (batch, heads, seq_len, head_dim) and log_decay
    (batch, heads, seq_len) holds log a_t <= 0. Computed in chunks: within a chunk as masked attention weighted by the
    decay between positions, across chunks by carrying the state, so it trains in parallel but has a fixed-size state.
    """
    b, h, t, d = q.shape
    c = RECURRENT_CHUNK
    pad = (-t) % c
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        log_decay = F.pad(log_decay, (0, pad))
    n = (t + pad) // c
    q, k, v = (x.reshape(b, h, n, c, d) for x in (q, k, v))
    cum = log_decay.float().reshape(b, h, n, c).cumsum(-1)  # log of the decay from the chunk start to each position
    causal = torch.ones(c, c, dtype=torch.bool, device=q.device).tril()
    weights = (cum[..., :, None] - cum[..., None, :]).masked_fill(~causal, float("-inf")).exp()
    out = ((q @ k.transpose(-1, -2)) * weights.to(q.dtype)) @ v  # within each chunk
    # Each chunk's own contribution to the state at its end, then the state carried across chunks
    to_end = (cum[..., -1:] - cum).exp().to(k.dtype)
    local = (k * to_end[..., None]).transpose(-1, -2) @ v  # (b, h, n, d, d)
    chunk_decay = cum[..., -1].exp()  # (b, h, n)
    state = torch.zeros(b, h, d, d, dtype=torch.float32, device=q.device)
    before = []
    for i in range(n):
        before.append(state)
        state = state * chunk_decay[:, :, i, None, None] + local[:, :, i].float()
    before = torch.stack(before, dim=2).to(q.dtype)  # the state entering each chunk
    out = out + (q * cum.exp().to(q.dtype)[..., None]) @ before
    return out.reshape(b, h, n * c, d)[:, :, :t]


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig, layer: int = 0):
        super().__init__()
        self.config = config
        self.recurrent = config.mixer in ("recurrent", "deltanet") and layer not in config.attention_layers
        self.delta = self.recurrent and config.mixer == "deltanet"
        if self.recurrent:
            assert config.num_kv_heads == config.num_heads, "recurrent layers don't support grouped-query attention"
            h = config.num_heads
            # Mamba-2's initialization: a_t = exp(-A * softplus(decay_proj(x) + dt_bias)), A in [1, 16] and the
            # softplus starting between 0.001 and 0.1, so heads range from short to long memory
            self.decay_proj = nn.Linear(config.model_dim, h, bias=False)
            self.A_log = nn.Parameter(torch.empty(h).uniform_(1, 16).log())
            dt = torch.exp(torch.empty(h).uniform_(math.log(1e-3), math.log(1e-1)))
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # the softplus inverse of dt
            # A short causal depthwise convolution on q, k and v, which linear RNNs rely on for local patterns
            self.conv = nn.Conv1d(3 * config.model_dim, 3 * config.model_dim, 4, groups=3 * config.model_dim,
                                  padding=3, bias=False)
            self.out_gate = nn.Linear(config.model_dim, config.model_dim, bias=False)
            self.out_norm = nn.RMSNorm(config.head_dim)
            if self.delta:  # each token's write strength, beta_t in (0, 1)
                self.beta_proj = nn.Linear(config.model_dim, h, bias=False)
        if config.value_residual:
            self.value_mix = nn.Parameter(torch.tensor(0.5))
        if config.free_value_residual and layer > 0:
            if self.recurrent or config.value_residual or config.dense_value_residual:
                raise ValueError("free_value_residual replaces value_residual and needs attention layers")
            self.value_own = nn.Parameter(torch.full((config.num_kv_heads,), 0.5))
            self.value_first = nn.Parameter(torch.full((config.num_kv_heads,), 0.5))
            if config.dynamic_value_residual:
                self.value_gate = nn.Linear(config.model_dim, 2 * config.num_kv_heads, bias=False)
                nn.init.zeros_(self.value_gate.weight)
        if config.dense_value_residual and layer > 0:
            if self.recurrent or config.value_residual:
                raise ValueError("dense_value_residual replaces value_residual and needs attention layers")
            self.value_own = nn.Parameter(torch.full((config.num_kv_heads,), 0.5))
            prev = torch.zeros(layer, config.num_kv_heads)
            prev[0] = 0.5
            self.value_prev = nn.Parameter(prev.flatten())  # 1D, so AdamW takes it rather than Muon
        
        # Projection matrices for query, key, and value
        # These will be reshaped to (num_heads, head_dim) for multi-head attention
        self.q_proj = nn.Linear(config.model_dim, config.model_dim, bias=False)
        kv_dim = config.num_kv_heads * config.head_dim
        self.k_proj = nn.Linear(config.model_dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.model_dim, kv_dim, bias=False)
        
        # Attention output projection
        # This allows for mixing information across the heads of the multi-head attention mechanism
        self.attention_out_proj = nn.Linear(config.model_dim, config.model_dim, bias=False)
        
        # SwiGLU MLP and activation layers
        expanded_dim = (8 / 3) * config.model_dim
        # 8/3 comes from a historical desire to roughly match the number of parameters with standard GLU
        # with an expansion factor of 4. Standard GLU uses 2 linear layers, while SwiGLU uses 3.
        # Accordingly, we multiply the expansion factor of 4 by 2/3 to get 8/3. 
        # This convention is used in Llama (see https://github.com/meta-llama/llama/blob/main/llama/model.py#L307)
        # and other models
        # In the SwiGLU paper: https://arxiv.org/pdf/2002.05202, this variant is denoted FFN_SwiGLU
        expanded_dim = math.ceil(expanded_dim / 256) * 256 # round up to nearest multiple of 256
        if config.mlp_dim > 0:
            expanded_dim = config.mlp_dim
        if config.moe_experts:
            if config.activation != "relu2":
                raise ValueError("moe_experts supports the ReLU² MLP only")
            e, hidden = config.moe_experts, expanded_dim * config.moe_top_k // config.moe_experts
            self.router = nn.Linear(config.model_dim, e, bias=False)
            self.expert_in = nn.Parameter(torch.randn(e, config.model_dim, hidden) * 0.02)
            self.expert_out = nn.Parameter(torch.randn(e, hidden, config.model_dim) * 0.02 / math.sqrt(2 * config.num_layers))
        else:
            self.mlp_expand = nn.Linear(config.model_dim, expanded_dim, bias=False)
            self.mlp_contract = nn.Linear(expanded_dim, config.model_dim, bias=False)
        if config.activation == "swiglu":
            self.glu_gate = nn.Linear(config.model_dim, expanded_dim, bias=False)
        
        self.attention_prenorm = nn.RMSNorm(config.model_dim)
        if config.parallel_block:
            if self.recurrent or config.moe_experts:
                raise ValueError("parallel_block needs attention layers and a dense MLP")
            self.input_projs = [self.q_proj, self.k_proj, self.v_proj, self.mlp_expand] + (
                [self.glu_gate] if config.activation == "swiglu" else [])
        else:
            self.mlp_prenorm = nn.RMSNorm(config.model_dim)
        if config.qk_norm:
            self.q_norm = nn.RMSNorm(config.head_dim)
            self.k_norm = nn.RMSNorm(config.head_dim)
        
    def apply_rope(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, num_heads, seq_len, head_dim)
        seq_len = x.size(2)
        if rope_cos.dim() == 2:  # the full tables, for positions 0 to seq_len - 1
            rope_cos, rope_sin = rope_cos[:seq_len], rope_sin[:seq_len]
        x1, x2 = torch.chunk(x, 2, dim=-1) # split along the model dimension
        x_swapped = torch.cat([-x2, x1], dim=-1) # merge the halves with negation to set up the -sin term
        # This realizes the ind j to ind j + d/2 pairing of cos and sin in the half-split RoPE formulation
        # Apply RoPE: x_rotated = x * cos + x_swapped * sin
        return x * rope_cos + x_swapped * rope_sin
        
    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                v_first: torch.Tensor | None = None, cache: KVCache | None = None,
                slot: int = 0, attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, model_dim = x.size()
        # Save the original input for residual connection
        x_orig = x
        # We use pre-norm
        x = self.attention_prenorm(x)
        # Compute multi-head attention
        head_outputs = []
        # Project to query, key, and value for each head
        if self.config.parallel_block:
            fused = x @ torch.cat([p.weight for p in self.input_projs]).T.to(x.dtype)
            q, k, v, *mlp_in = fused.split([p.out_features for p in self.input_projs], dim=-1)
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        if self.recurrent:
            return self.recurrent_forward(x, x_orig, q, k, v, v_first, cache, slot)
        # Reshape to (batch_size, seq_len, num_heads, head_dim)
        # then (batch_size, num_heads, seq_len, head_dim) for multi-head attention
        q = q.view(batch_size, seq_len, self.config.num_heads, self.config.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2)
        # Value residual: later layers blend in the first layer's values, which are returned for them to use
        if self.config.dense_value_residual:  # v_first is then the list of every earlier layer's own values
            values = [] if v_first is None else v_first
            if values:
                prev = self.value_prev.view(len(values), -1).to(v.dtype)
                mixed = self.value_own.view(1, -1, 1, 1).to(v.dtype) * v + torch.einsum("jbhtd,jh->bhtd", torch.stack(values), prev)
            else:
                mixed = v
            v_first, v = values + [v], mixed
        elif v_first is None:
            v_first = v
        elif self.config.free_value_residual:
            own, first = self.value_own.view(1, -1, 1, 1).to(v.dtype), self.value_first.view(1, -1, 1, 1).to(v.dtype)
            if self.config.dynamic_value_residual:  # (batch, seq, 2 * heads) -> two (batch, heads, seq, 1) terms
                gate = self.value_gate(x).transpose(1, 2).unsqueeze(-1)
                own, first = own + gate[:, 0::2], first + gate[:, 1::2]
            v = own * v + first * v_first
        elif self.config.value_residual:
            v = self.value_mix * v + (1 - self.value_mix) * v_first
        if self.config.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        # Apply RoPE positional embeddings to the query and key projections
        q = self.apply_rope(q, rope_cos, rope_sin)
        k = self.apply_rope(k, rope_cos, rope_sin)
        if cache is not None:
            k, v = cache.write(slot, k, v)
        # Grouped-query attention: each group of query heads shares one key/value head
        kv_repeats = self.config.num_heads // self.config.num_kv_heads
        if kv_repeats > 1:
            k = k.repeat_interleave(kv_repeats, dim=1)
            v = v.repeat_interleave(kv_repeats, dim=1)
        # Perform causal multi-head attention
        if cache is not None:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=cache.mask)
        elif attn_mask is not None:  # prefix-LM blocks (bidirectional_prompt)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.config.dropout)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.config.dropout, is_causal=True)
        # Reshape to (batch_size, seq_len, num_heads, head_dim) then (batch_size, seq_len, model_dim)
        # to effectively concatenate the outputs from all heads
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, model_dim)
        # Perform the output projection to mix information across heads
        x = self.attention_out_proj(attn_out)
        if self.config.parallel_block:
            if self.config.activation == "swiglu":
                mlp_out = self.mlp_contract(mlp_in[0] * F.silu(mlp_in[1]))
            else:
                mlp_out = self.mlp_contract(F.relu(mlp_in[0]) ** 2)
            return x_orig + x + mlp_out, v_first
        # Apply first residual
        x = x + x_orig
        x_orig = x
        # Apply second RMSNorm pre-norm
        x = self.mlp_prenorm(x)
        # Apply SwiGLU MLP and activation
        if self.config.moe_experts:
            x = self.moe(x)
        elif self.config.activation == "swiglu":
            x = self.mlp_contract(self.mlp_expand(x) * F.silu(self.glu_gate(x)))
        else:
            x = self.mlp_contract(F.relu(self.mlp_expand(x)) ** 2)
        # Apply second residual connection
        x = x + x_orig
        return x, v_first

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        """Top-k routed ReLU² experts: tokens sorted by expert, both matmuls as grouped GEMMs, outputs weighted back."""
        shape, k = x.shape, self.config.moe_top_k
        x = x.reshape(-1, shape[-1])
        probs = F.softmax(self.router(x).float(), dim=-1)
        weight, expert = probs.topk(k, dim=-1)
        weight = weight / weight.sum(-1, keepdim=True)
        expert, order = expert.flatten().sort(stable=True)
        token = order // k
        counts = torch.bincount(expert, minlength=self.config.moe_experts)
        offsets = counts.cumsum(0).to(torch.int32)
        dtype = x.dtype if x.dtype == torch.bfloat16 else torch.bfloat16
        h = torch._grouped_mm(x[token].to(dtype), self.expert_in.to(dtype), offs=offsets)
        y = torch._grouped_mm((F.relu(h) ** 2).to(dtype), self.expert_out.to(dtype), offs=offsets)  # autocast runs pow in fp32
        y = y * weight.flatten()[order].unsqueeze(-1).to(y.dtype)
        return torch.zeros_like(x, dtype=y.dtype).index_add_(0, token, y).to(x.dtype).reshape(shape)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp_prenorm(x)
        if self.config.moe_experts:
            return x + self.moe(h)
        if self.config.activation == "swiglu":
            return x + self.mlp_contract(self.mlp_expand(h) * F.silu(self.glu_gate(h)))
        return x + self.mlp_contract(F.relu(self.mlp_expand(h)) ** 2)

    def recurrent_forward(self, x, x_orig, q, k, v, v_first, cache, slot):
        c = self.config
        batch_size, seq_len, model_dim = x.size()
        # The causal convolution as shifted multiply-adds, which compile fuses (cuDNN's depthwise kernel was ~14% of the
        # step); tap j of self.conv's weight multiplies the input 3 - j positions back, as Conv1d with padding 3 does.
        # In generation, the inputs before this pass come from the cache instead of zeros
        qkv_in = torch.cat([q, k, v], dim=-1)
        taps = self.conv.weight.shape[-1]
        if cache is not None:
            padded = torch.cat([cache.convs[slot].to(qkv_in.dtype), qkv_in], dim=1)
            lengths = cache.lengths
        else:
            padded = F.pad(qkv_in, (0, 0, taps - 1, 0))
        weight = self.conv.weight[:, 0].to(qkv_in.dtype)  # (channels, taps)
        qkv = sum(padded[:, j:j + seq_len] * weight[:, j] for j in range(taps))
        q, k, v = (F.silu(t).view(batch_size, seq_len, c.num_heads, c.head_dim).transpose(1, 2)
                   for t in qkv.chunk(3, dim=-1))
        if v_first is None:
            v_first = v
        elif c.value_residual:
            v = self.value_mix * v + (1 - self.value_mix) * v_first
        if self.delta:  # the delta rule needs unit-length keys; queries are normalized the same way
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        elif c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = q / math.sqrt(c.head_dim)  # with normalized keys, each update's size is bounded
        log_decay = (-self.A_log.exp() * F.softplus(self.decay_proj(x).float() + self.dt_bias)).transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2) if self.delta else None
        if cache is not None and lengths is not None:  # padding: decay 1 and a zero key leave the state as it was
            real = torch.arange(seq_len, device=x.device)[None] < lengths[:, None]  # (batch, seq_len)
            log_decay = log_decay * real[:, None]
            k = k * real[:, None, :, None].to(k.dtype)
        if cache is None:
            out, _ = recurrent_chunked(q, k, v, log_decay, beta)
        else:
            state = cache.states[slot]
            if seq_len == 1:  # a decode step: plain tensor ops, which a CUDA graph can capture
                out, final = recurrent_steps(q, k, v, log_decay, beta, state)
            else:
                out, final = recurrent_chunked(q, k, v, log_decay, beta, state)
            # Rows fed at the last position are empty or busy elsewhere (generate's convention), so they keep their state
            keep = (cache.positions[:, -1] >= c.max_seq_len - 1)
            state.copy_(torch.where(keep[:, None, None, None], state, final))
            conv = cache.convs[slot]
            if lengths is not None:  # the inputs at each row's last taps - 1 real positions (padded index = position + 3)
                index = lengths[:, None] + torch.arange(taps - 1, device=x.device)[None]
                recent = padded.gather(1, index[..., None].expand(-1, -1, padded.size(-1)))
            else:
                recent = padded[:, -(taps - 1):]
            conv.copy_(torch.where(keep[:, None, None], conv, recent.to(conv.dtype)))
        out = self.out_norm(out)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, model_dim) * F.silu(self.out_gate(x))
        return self.mlp(self.attention_out_proj(out) + x_orig), v_first

class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        embed_dim = config.embed_dim if config.embed_dim > 0 else config.model_dim
        self.token_embedding = nn.Embedding(config.vocab_size, embed_dim)
        if config.bigram_rows > 0:
            self.bigram_embedding = nn.Embedding(config.bigram_rows, embed_dim)
        self.factorized = embed_dim < config.model_dim
        if self.factorized:
            self.embed_in = nn.Linear(embed_dim, config.model_dim, bias=False)
            self.embed_out = nn.Linear(config.model_dim, embed_dim, bias=False)
        
        # Compute RoPE frequencies
        # RoPE paper: https://arxiv.org/pdf/2104.09864
        # (I hate that the paper called these frequencies theta, since theta is usually for angles)
        freqs = config.rope_base ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
        # Calculate angles for each position in the sequence
        # by multiplying the frequencies by the position indices
        positions = torch.arange(0, config.max_seq_len).float()
        angles = torch.outer(positions, freqs) # shape: (max_seq_len, head_dim // 2)
        # Calculate the cosine and sine of the angles, then concat
        # The concat is due to us using the half-split version of RoPE
        # where ind j in cos pairs with ind j + d/2 in sin, where d is the head dimension
        # This is the version used in LLaMA and preserves locality better than the original RoPE formulation
        rope_cos = torch.cat([angles.cos(), angles.cos()], dim=-1) # shape: (max_seq_len, head_dim)
        rope_sin = torch.cat([angles.sin(), angles.sin()], dim=-1) # shape: (max_seq_len, head_dim)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.transformer_layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_layers)
        ])
        
        if config.embed_skip:
            if config.num_loops > 1:
                raise ValueError("embed_skip doesn't support looped layers")
            self.embed_skip = nn.Parameter(torch.zeros(config.num_layers))
        self.vocab_prenorm = nn.RMSNorm(config.model_dim)
        self.vocab_projection = nn.Linear(embed_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.vocab_projection.weight = self.token_embedding.weight # weight tying
        # This makes the token embedding and output vocab projection share the same weights,
        # making them work in the same embedding space, which saves parameters
        
        # Setting initialization for Linear and Embedding layers to
        # the normal distribution with mean 0 and std 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
        if config.bigram_rows > 0:
            nn.init.zeros_(self.bigram_embedding.weight)
        for name, p in self.named_parameters():  # the dynamic value-residual gates start at zero (free value residual)
            if name.endswith("value_gate.weight"):
                nn.init.zeros_(p)

        # Scaling residual-writing projections by 1/sqrt(2 * num_layers) to stabilize training
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("mlp_contract.weight"):
                if config.zero_init_residual:
                    nn.init.zeros_(p)
                else:
                    nn.init.normal_(p, mean=0.0, std=residual_std)

    def make_cache(self, batch_size: int, dtype: torch.dtype = torch.bfloat16, length: int = 0) -> KVCache:
        """A KV cache for batch_size rows of up to length tokens (max_seq_len by default)."""
        c = self.config
        layers = list(self.transformer_layers)
        if c.num_loops > 1:
            layers = layers[:c.loop_start] + layers[c.loop_start:c.loop_end] * c.num_loops + layers[c.loop_end:]
        shape = (batch_size, c.num_kv_heads, length or c.max_seq_len, c.head_dim)
        device = self.rope_cos.device
        attention = lambda: [torch.zeros(shape, dtype=dtype, device=device) if not l.recurrent else None for l in layers]
        recurrent = lambda shape, dtype: [torch.zeros(shape, dtype=dtype, device=device) if l.recurrent else None
                                          for l in layers]
        return KVCache(attention(), attention(),
                       recurrent((batch_size, c.num_heads, c.head_dim, c.head_dim), torch.float32),
                       recurrent((batch_size, 3, 3 * c.model_dim), dtype))

    def forward(self, input_tokens: torch.Tensor, return_hidden: bool = False, cache: KVCache | None = None,
                positions: torch.Tensor | None = None, select: torch.Tensor | None = None,
                used: int | None = None, lengths: torch.Tensor | None = None,
                blocks: torch.Tensor | None = None) -> torch.Tensor:
        """
        With a cache, positions (batch, seq_len) gives each token's position (below max_seq_len), and the keys and
        values are added to the cache (recurrent layers update their state); used and lengths are passed to
        KVCache.start. select (batch,) picks one index along
        seq_len per row, so only those logits are computed.
        """
        if cache is not None:
            assert self.config.bigram_rows == 0, "the bigram embedding needs the previous token, which a cache lacks"
            cache.start(positions, used, lengths)
            rope_cos, rope_sin = self.rope_cos[positions].unsqueeze(1), self.rope_sin[positions].unsqueeze(1)
        else:
            rope_cos, rope_sin = self.rope_cos, self.rope_sin
        assert input_tokens.size(1) <= self.config.max_seq_len, (
            f"Input sequence length ({input_tokens.size(1)}) "
            f"exceeds maximum sequence length ({self.config.max_seq_len})"
        ) # Otherwise we would be indexing out of bounds in the RoPE buffers
        x = self.token_embedding(input_tokens)
        if self.config.bigram_rows > 0:
            # Hash the pair into a table row. The first position has no previous token, so it uses id 0
            previous = F.pad(input_tokens[:, :-1], (1, 0))
            x = x + self.bigram_embedding((previous * 1_000_003 + input_tokens) % self.config.bigram_rows)
        if self.factorized:
            x = self.embed_in(x)
        c = self.config
        layers = list(self.transformer_layers)
        if c.num_loops > 1:
            layers = layers[:c.loop_start] + layers[c.loop_start:c.loop_end] * c.num_loops + layers[c.loop_end:]
        embedded = x
        # blocks (batch, seq_len): block_ids of the tokens, for prefix-LM attention (uncached passes only)
        attn_mask = prefix_mask(blocks) if blocks is not None and cache is None else None
        v_first = None
        for i, layer in enumerate(layers):
            if c.embed_skip:
                x = x + self.embed_skip[i] * embedded
            x, v_first = layer(x, rope_cos, rope_sin, v_first if i > 0 else None, cache, i, attn_mask)
        if select is not None:
            x = x[torch.arange(x.size(0), device=x.device), select].unsqueeze(1)
        x = self.vocab_prenorm(x)
        if self.factorized:
            x = self.embed_out(x)
        if return_hidden:
            return x # the state just before the output head, so a caller can score only some of the vocab
        x = self.vocab_projection(x)
        if c.logit_softcap > 0:
            x = c.logit_softcap * torch.tanh(x / c.logit_softcap)
        return x
    

_memory_capped = False


def cap_gpu_memory():
    """
    Limits PyTorch to the GPU memory that is free when the script starts, so a run that needs more fails with an
    out-of-memory error. Without this, the Windows driver lets a WSL process spill past the card's memory into system
    RAM, which runs several times slower without saying so (rl-curriculum peaked at 14.8GB on a 12GB card), and its
    "Prefer No Sysmem Fallback" setting has no effect under WSL (driver 621.01). The limit is set once, so memory
    another program takes later can still push a run into system RAM by that amount.
    """
    global _memory_capped
    if _memory_capped or not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(free / total)
    _memory_capped = True
    print(f"GPU memory limit: {free / 1e9:.1f}GB of {total / 1e9:.1f}GB", flush=True)


if __name__ == "__main__":
    # Test the model, to make sure it runs without errors
    batch_size = 2 # Test batch size
    seq_len = 128  # Test sequence length
    loss_tolerance = 0.5 # Allowable deviation from expected loss (which is log(vocab_size))
    config = TransformerConfig()
    model = Transformer(config)
    test_input = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    output = model(test_input)
    assert output.shape == (batch_size, seq_len, config.vocab_size), (
        f"Output shape {output.shape} does not match expected shape "
        f"({batch_size}, {seq_len}, {config.vocab_size})"
    )
    random_targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(output.view(-1, config.vocab_size), random_targets.view(-1))
    assert torch.isfinite(output).all(), "Output contains non-finite values (NaN or Inf)"
    assert abs(loss.item() - math.log(config.vocab_size)) < loss_tolerance, (
        f"Test loss {loss.item():.4f} deviates from expected loss "
        f"{math.log(config.vocab_size):.4f} by more than {loss_tolerance:.4f}"
    )
    print("Success! The model initialized and ran a forward pass without errors.")