"""Parth GPT core package.

This package holds the shared building blocks used across the entire project:
- `config.py`: Model sizes (presets) and fixed special token IDs.
- `model.py`: The Llama-style neural network (Transformer) written in pure PyTorch.
- `data.py`: Fast memory-mapped dataset reader for pre-tokenized `.bin` shards.
- `hf_sync.py`: Helpers to upload/download checkpoints and data via Hugging Face Hub
  (or a local folder when testing offline).
"""

from parthgpt.config import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    PRESETS,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN_ID,
    USER_TOKEN_ID,
    ModelConfig,
    get_preset,
)
from parthgpt.model import ParthGPT

__all__ = [
    "ASSISTANT_TOKEN_ID",
    "END_TOKEN_ID",
    "EOS_TOKEN_ID",
    "ModelConfig",
    "PAD_TOKEN_ID",
    "PRESETS",
    "ParthGPT",
    "SPECIAL_TOKENS",
    "SYSTEM_TOKEN_ID",
    "USER_TOKEN_ID",
    "get_preset",
]
