"""Model configurations, special tokens, and training presets for Parth GPT.

What this file does and where it fits:
Before any training happens, every script (`train_tokenizer.py`, `prepare_data.py`,
`train_worker.py`, `diloco_merge.py`) needs to agree on two things:
1. Special token IDs (like where a story ends or where a user chat message starts).
2. The exact shape of the neural network (how many layers, how wide each layer is, etc.).

Keeping these in one file guarantees that a model trained across Kaggle, Colab,
and Studio Lab always uses the exact same blueprint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Special tokens baked into the tokenizer from day 1.
# Even though Phase 1 only pretrains on plain stories/web text (using <|endoftext|>),
# reserving <|system|>, <|user|>, <|assistant|>, and <|end|> right now means
# we won't have to resize the embedding table later during chat fine-tuning (SFT).
SPECIAL_TOKENS: list[str] = [
    "<|endoftext|>",  # ID 0: Marks the end of a document/story
    "<|pad|>",        # ID 1: Padding token (unused during packed pretraining, handy for SFT)
    "<|system|>",     # ID 2: Marks system instructions in Phase 2 chat
    "<|user|>",       # ID 3: Marks the human's message in Phase 2 chat
    "<|assistant|>",  # ID 4: Marks Parth GPT's reply in Phase 2 chat
    "<|end|>",        # ID 5: Marks the end of one chat turn in Phase 2
    "<|reserved_0|>", # ID 6: Extra slot for future experiments
    "<|reserved_1|>", # ID 7: Extra slot for future experiments
]

EOS_TOKEN_ID = 0
PAD_TOKEN_ID = 1
SYSTEM_TOKEN_ID = 2
USER_TOKEN_ID = 3
ASSISTANT_TOKEN_ID = 4
END_TOKEN_ID = 5


@dataclass
class ModelConfig:
    """Blueprint for the Parth GPT Transformer architecture.

    Every dimension is chosen to be a clean multiple of 64 so NVIDIA T4 Tensor
    Cores can multiply matrices at peak FP16 speed.
    """

    vocab_size: int = 16384
    d_model: int = 512            # Width of each token's hidden representation ("meaning vector")
    n_layers: int = 16            # How many Transformer blocks are stacked on top of each other
    n_heads: int = 8              # Number of Query attention heads
    n_kv_heads: int = 4           # Number of Key/Value heads (Grouped-Query Attention: 2 Q per KV)
    ffn_dim: int = 1536           # Inner width of the SwiGLU feed-forward network
    max_seq_len: int = 1024       # Maximum context window (how many tokens the model sees at once)
    rope_theta: float = 10000.0   # Base frequency for Rotary Positional Embeddings (RoPE)
    norm_eps: float = 1e-5        # Tiny number added inside RMSNorm to prevent division by zero
    tie_word_embeddings: bool = True  # Share weights between input embed_tokens and output lm_head
    dropout: float = 0.0          # Modern LLMs typically use 0.0 dropout during pretraining
    z_loss_weight: float = 1e-4   # Tiny logit penalty during training to keep FP16 stable
    use_math_attention: bool = False  # Optional pure-matmul attention fallback for older XLA/TPU builds

    def __post_init__(self) -> None:
        if self.vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must exceed special token count ({len(SPECIAL_TOKENS)})."
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even so RoPE can rotate pairs of features."
            )

    @property
    def head_dim(self) -> int:
        """Size of each individual attention head (d_model // n_heads)."""
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a plain JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        """Reconstruct a ModelConfig from a dictionary saved inside a checkpoint."""
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


# Pre-verified model sizes:
# - nano:      43,790,848 params (~175 MB FP32 ckpt) - fast TinyStories experiments
# - base:      58,737,152 params (~235 MB FP32 ckpt) - default ~59M exhibition model
# - medium:   125,857,536 params (~503 MB FP32 ckpt) - larger run if you have lots of GPU hours
# - tiny_test:    ~132K params                        - instant CPU test model
PRESETS: dict[str, ModelConfig] = {
    "nano": ModelConfig(
        vocab_size=16384,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        ffn_dim=1408,
        max_seq_len=1024,
    ),
    "base": ModelConfig(
        vocab_size=16384,
        d_model=512,
        n_layers=16,
        n_heads=8,
        n_kv_heads=4,
        ffn_dim=1536,
        max_seq_len=1024,
    ),
    "medium": ModelConfig(
        vocab_size=16384,
        d_model=768,
        n_layers=18,
        n_heads=12,
        n_kv_heads=4,
        ffn_dim=2048,
        max_seq_len=1024,
    ),
    "tiny_test": ModelConfig(
        vocab_size=512,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=64,
    ),
}


def get_preset(name: str, **overrides: Any) -> ModelConfig:
    """Return a copy of a named ModelConfig preset with optional field overrides."""
    if name not in PRESETS:
        available = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    data = PRESETS[name].to_dict()
    for key, value in overrides.items():
        if value is not None:
            data[key] = value
    return ModelConfig.from_dict(data)
