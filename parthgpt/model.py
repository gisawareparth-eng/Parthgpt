"""Llama-style Decoder-Only Transformer architecture for Parth GPT.

What this file does and where it fits:
This IS the neural network ("brain") of Parth GPT. Given a sequence of token IDs
like [124, 881, 42], it outputs a probability score for every token in the
vocabulary for what comes next.

How data flows through the model (with tensor shapes):
  input_ids [B, T]  (B = batch size, T = sequence length)
    -> embed_tokens: looks up a vector of size D (d_model) for each token -> [B, T, D]
    -> 16 x TransformerBlock:
         1. RMSNorm -> Grouped-Query Attention (with RoPE) + residual connection
         2. RMSNorm -> SwiGLU Feed-Forward Network        + residual connection
    -> final RMSNorm -> [B, T, D]
    -> lm_head (shares weights with embed_tokens) -> logits [B, T, vocab_size]

Why this specific design:
- Matches modern LLMs (Llama 3 / SmolLM / Qwen style): Pre-RMSNorm, RoPE, GQA, SwiGLU.
- Uses Hugging Face's "rotate-half" RoPE convention and standard layer names so a
  trained checkpoint can later be converted directly to GGUF (llama.cpp) with
  zero weight permutation bugs.
- Keeps normalization, RoPE math, and cross-entropy loss in float32 so training
  in float16 on free NVIDIA T4 GPUs stays numerically rock-solid.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from parthgpt.config import EOS_TOKEN_ID, ModelConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Keeps the magnitude of activations steady across layers. Unlike LayerNorm,
    RMSNorm skips subtracting the mean, making it faster while working just as well.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always compute the squaring + mean in float32!
        # On T4 GPUs running in float16 (max value ~65,504), squaring activations
        # directly in float16 can overflow to Inf -> NaN. Upcasting fixes that.
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * inv_rms).to(dtype=x.dtype)
        return normed * self.weight.to(dtype=x.dtype)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings (RoPE).

    Transformers process all tokens in parallel, so without position info they
    wouldn't know word order. RoPE encodes position by rotating Query and Key
    vectors by an angle proportional to their position index (0, 1, 2, ...).

    Uses Hugging Face's 'rotate-half' pairing (splitting head_dim into first half
    and second half) so weights export cleanly to llama.cpp GGUF later.
    """
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, dtype=torch.float32, device=device) / half_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # Outer product: [max_seq_len, half_dim]
    freqs = torch.outer(positions, inv_freq)
    # Duplicate halves so cos/sin match full [max_seq_len, head_dim]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swap and negate the two halves of the last dimension: [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Query and Key tensors by their token positions.

    Args:
        q: [B, n_heads, T, head_dim]
        k: [B, n_kv_heads, T, head_dim]
        cos, sin: [T, head_dim] sliced for the current sequence positions
    """
    # Broadcast [1, 1, T, head_dim] across batch and heads; compute in float32 for precision
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q.float() * cos_b) + (rotate_half(q.float()) * sin_b)
    k_rot = (k.float() * cos_b) + (rotate_half(k.float()) * sin_b)
    return q_rot.to(dtype=q.dtype), k_rot.to(dtype=k.dtype)


class GroupedQueryAttention(nn.Module):
    """Causal Self-Attention with Grouped-Query Attention (GQA).

    Every token creates a Query (what am I looking for?), Key (what do I contain?),
    and Value (what info do I share?). With GQA, multiple Query heads share fewer
    Key/Value heads (e.g., 8 Q heads share 4 KV heads), cutting KV-cache memory
    in half during offline laptop generation without hurting quality.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout
        self.use_math_attention = config.use_math_attention

        # No bias terms (modern Llama convention: slightly fewer params, cleaner scaling)
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        bsz, seq_len, _ = x.shape

        # Project and reshape into attention heads: [B, n_heads, T, head_dim]
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Inject relative position information into Q and K
        q, k = apply_rope(q, k, cos, sin)

        # If generating one token at a time with KV-cache, append past keys/values
        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.shape[2]
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Store compact KV cache BEFORE repeating KV heads for GQA
        present_kv = (k, v) if use_cache else None

        # Expand KV heads to match Query head count (e.g., 4 KV -> 8 Q)
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        drop_p = self.dropout if self.training else 0.0

        # PyTorch's scaled_dot_product_attention automatically picks fast GPU kernels
        # (Memory-Efficient Attention on NVIDIA T4 FP16).
        # Note on causal masking with KV-cache:
        # - During training / fresh prefill (past_kv is None): is_causal=True works directly.
        # - During 1-token autoregressive decode (seq_len == 1): the single new token sits
        #   at the end, so it is allowed to attend to ALL cached tokens -> is_causal=False.
        # - During multi-token continuation with a cache (past_kv is not None and seq_len > 1):
        #   PyTorch's built-in is_causal=True assumes a top-left triangular mask (wrong offset!),
        #   so we build an explicit causal mask shifted by past_len.
        if self.use_math_attention:
            total_len = past_len + seq_len
            scores = torch.matmul(q, k_attn.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if past_kv is None or seq_len > 1:
                q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                causal_mask = k_pos <= q_pos
                scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
            attn_weights = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
            if drop_p > 0.0:
                attn_weights = F.dropout(attn_weights, p=drop_p, training=self.training)
            attn_out = torch.matmul(attn_weights, v_attn)
        elif past_kv is None:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, dropout_p=drop_p, is_causal=True
            )
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, dropout_p=0.0, is_causal=False
            )
        else:
            total_len = past_len + seq_len
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # [seq_len, total_len], True = allowed to attend
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=drop_p, is_causal=False
            )

        # Merge heads back into [B, T, d_model] and apply output projection
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out), present_kv


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network.

    After Attention gathers context from other tokens, this MLP thinks about each
    token's vector individually. SwiGLU uses a learnable 'gate' (activated by SiLU)
    to filter information, which consistently beats plain ReLU/GELU in small LLMs.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_dim, bias=False)
        self.down_proj = nn.Linear(config.ffn_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """One complete Pre-Norm Transformer layer: Attention + SwiGLU MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        # Residual connection ("skip highway"): x = x + sublayer(norm(x))
        attn_out, present_kv = self.self_attn(
            self.input_layernorm(x), cos, sin, past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class ParthGPT(nn.Module):
    """Complete Parth GPT language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: reuse the exact same matrix for converting token IDs -> vectors
        # and converting final vectors -> vocabulary scores. Saves ~8.4M parameters!
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Precompute RoPE tables once; persistent=False keeps checkpoints small & clean
        cos, sin = precompute_rope_freqs(
            config.head_dim, config.max_seq_len, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._apply_residual_scaling()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_residual_scaling(self) -> None:
        """Scale residual output projections by 1/sqrt(2*n_layers) (GPT-2 / Llama trick).

        Prevents the residual stream variance from growing as we stack 16+ layers.
        """
        scale = 1.0 / math.sqrt(2 * self.config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=0.02 * scale)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Trade ~25% extra compute to save activation VRAM (handy for 125M medium preset)."""
        self.gradient_checkpointing = enabled

    def _get_rope_slice(
        self, start_pos: int, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + seq_len
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence position {end_pos} exceeds max_seq_len ({self.config.max_seq_len})."
            )
        cos = self.rope_cos[start_pos:end_pos].to(device=device)
        sin = self.rope_sin[start_pos:end_pos].to(device=device)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[list[KVCache]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[KVCache]]]:
        """Run a forward pass (and compute training loss if `targets` are supplied)."""
        _, seq_len = input_ids.shape
        start_pos = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        cos, sin = self._get_rope_slice(start_pos, seq_len, input_ids.device)

        x = self.embed_tokens(input_ids)  # [B, T, d_model]
        next_kv_cache: list[KVCache] = []

        for idx, layer in enumerate(self.layers):
            layer_past = None if past_key_values is None else past_key_values[idx]
            if self.gradient_checkpointing and self.training and not use_cache:
                # Recompute intermediate activations on backward pass to save VRAM
                x, _ = checkpoint(
                    layer, x, cos, sin, None, False, use_reentrant=False
                )
            else:
                x, present_kv = layer(
                    x, cos, sin, past_kv=layer_past, use_cache=use_cache
                )
                if use_cache and present_kv is not None:
                    next_kv_cache.append(present_kv)

        x = self.norm(x)

        # Optimization: during inference (no targets, no full logits needed), callers
        # still may want full logits, so keep lm_head simple and predictable.
        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            # Compute loss in float32 for numerical accuracy (avoids FP16 softmax underflow)
            logits_fp32 = logits.float()
            ce_loss = F.cross_entropy(
                logits_fp32.view(-1, logits_fp32.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            # Small z-loss keeps logit magnitudes bounded during long FP16 training;
            # omitted in eval() so reported validation loss reflects true perplexity = exp(loss).
            if self.training and self.config.z_loss_weight > 0.0:
                z_loss = (
                    self.config.z_loss_weight
                    * torch.logsumexp(logits_fp32, dim=-1).pow(2).mean()
                )
                loss = ce_loss + z_loss
            else:
                loss = ce_loss

        return logits, loss, (next_kv_cache if use_cache else None)

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique trainable parameters (never double-counting tied weights)."""
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            ptr = param.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += param.numel()
        if non_embedding:
            total -= self.embed_tokens.weight.numel()
        return total

    def configure_optimizers(
        self,
        lr: float,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cpu",
    ) -> torch.optim.AdamW:
        """Build AdamW with proper weight-decay grouping.

        Rule of thumb in modern LLMs:
        - 2D+ weight matrices (Linear layers, embeddings) get weight decay (0.1).
        - 1D scale parameters (RMSNorm weights) do NOT get weight decay (0.0).
        """
        seen: set[int] = set()
        decay_params: list[torch.nn.Parameter] = []
        nodecay_params: list[torch.nn.Parameter] = []

        for param in self.parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        # Fused AdamW runs all weight updates in one fast CUDA kernel when available
        use_fused = device_type == "cuda"
        try:
            return torch.optim.AdamW(optim_groups, lr=lr, betas=betas, fused=use_fused)
        except TypeError:
            return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = EOS_TOKEN_ID,
    ) -> torch.Tensor:
        """Autoregressively generate new tokens using the KV-cache for speed."""
        was_training = self.training
        self.eval()
        try:
            tokens = input_ids
            if tokens.shape[1] > self.config.max_seq_len:
                tokens = tokens[:, -self.config.max_seq_len :]

            # 1. Prefill: process the prompt once and build the initial KV cache
            logits, _, past_kv = self(tokens, use_cache=True)

            for _ in range(max_new_tokens):
                next_logits = logits[:, -1, :].float()  # [B, vocab_size]

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature

                    # Top-K filtering: keep only the K highest-scoring tokens
                    if top_k > 0 and top_k < scaled.shape[-1]:
                        kth_vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < kth_vals[:, -1:], float("-inf"))

                    # Top-P (nucleus) filtering: keep smallest set of tokens summing to >= p
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(probs, dim=-1)
                        remove_mask = cum_probs > top_p
                        # Always keep at least the single top token
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        scaled = torch.zeros_like(scaled).scatter_(-1, sorted_idx, sorted_logits)

                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                tokens = torch.cat([tokens, next_token], dim=1)

                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

                # If the sequence reaches max_seq_len, drop cache and re-prefill a cropped window
                if past_kv is not None and past_kv[0][0].shape[2] >= self.config.max_seq_len:
                    window = tokens[:, -self.config.max_seq_len + 1 :]
                    logits, _, past_kv = self(window, use_cache=True)
                else:
                    # Fast 1-token decode step reusing past_kv
                    logits, _, past_kv = self(next_token, past_key_values=past_kv, use_cache=True)

            return tokens
        finally:
            if was_training:
                self.train()
