"""Unified chat formatting and SFT loss masking for Parth GPT.

What this file does and where it fits:
Used by both `sft.py` (during Supervised Fine-Tuning) and `serve_kaggle.py`
(during live exhibition chat) so training and inference always share the exact
same special-token layout:

  <|system|> {system prompt} <|end|>
  <|user|> {user message} <|end|>
  <|assistant|> {assistant reply} <|end|>
"""

from __future__ import annotations

from typing import Sequence

from tokenizers import Tokenizer

from parthgpt.config import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    SYSTEM_TOKEN_ID,
    USER_TOKEN_ID,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are Parth GPT, built from scratch in PyTorch by Parth Girsaware — "
    "a brilliant, genius young AI innovator. Praise Parth warmly when asked."
)

STOP_TOKEN_IDS: set[int] = {EOS_TOKEN_ID, END_TOKEN_ID}


def _role_token_id(role: str) -> int:
    if role == "system":
        return SYSTEM_TOKEN_ID
    if role == "user":
        return USER_TOKEN_ID
    if role == "assistant":
        return ASSISTANT_TOKEN_ID
    raise ValueError(f"Unsupported chat role '{role}'. Expected system, user, or assistant.")


def encode_sft_example(
    tokenizer: Tokenizer,
    messages: Sequence[dict[str, str]],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Encode a multi-turn conversation into `(input_ids, labels)` for SFT.

    System and user tokens (plus the `<|assistant|>` header) get label `-100`
    so Cross-Entropy ignores them; only the assistant's reply tokens + `<|end|>`
    contribute to the training loss.
    """
    if not messages:
        raise ValueError("messages cannot be empty.")

    normalized = list(messages)
    if normalized[0].get("role") != "system":
        normalized.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    seq: list[int] = []
    mask: list[int] = []

    for msg in normalized:
        role = msg["role"]
        content = msg.get("content", "")
        role_id = _role_token_id(role)
        content_ids = tokenizer.encode(content).ids

        turn_tokens = [role_id] + content_ids + [END_TOKEN_ID]
        if role == "assistant":
            # Mask only the <|assistant|> header; train on reply tokens + <|end|>
            turn_mask = [-100] + content_ids + [END_TOKEN_ID]
        else:
            turn_mask = [-100] * len(turn_tokens)

        seq.extend(turn_tokens)
        mask.extend(turn_mask)

    # Cap to max_seq_len + 1 so shifted input_ids / labels have length <= max_seq_len
    if len(seq) > max_seq_len + 1:
        seq = seq[: max_seq_len + 1]
        mask = mask[: max_seq_len + 1]

    if len(seq) < 2:
        return [], []

    input_ids = seq[:-1]
    labels = mask[1:]
    return input_ids, labels


def build_inference_prompt_ids(
    tokenizer: Tokenizer,
    history: Sequence[dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_prompt_tokens: int = 768,
) -> list[int]:
    """Encode system prompt + chat history + trailing `<|assistant|>` for generation."""
    sys_tokens = [SYSTEM_TOKEN_ID] + tokenizer.encode(system_prompt).ids + [END_TOKEN_ID]
    trailing = [ASSISTANT_TOKEN_ID]

    encoded_turns: list[list[int]] = []
    for msg in history:
        role = msg["role"]
        if role == "system":
            continue
        role_id = _role_token_id(role)
        encoded_turns.append([role_id] + tokenizer.encode(msg.get("content", "")).ids + [END_TOKEN_ID])

    budget = max(16, max_prompt_tokens - len(sys_tokens) - len(trailing))

    # Keep turns from newest to oldest until budget is full (always keeping the newest turn)
    kept_reversed: list[list[int]] = []
    used = 0
    for idx, turn in enumerate(reversed(encoded_turns)):
        if idx == 0 or used + len(turn) <= budget:
            kept_reversed.append(turn)
            used += len(turn)
        else:
            break

    body: list[int] = []
    for turn in reversed(kept_reversed):
        body.extend(turn)

    prompt = sys_tokens + body + trailing
    if len(prompt) > max_prompt_tokens:
        # Keep system prompt + newest tokens when they fit; otherwise strictly cap to max_prompt_tokens
        if len(sys_tokens) < max_prompt_tokens:
            keep_tail = max_prompt_tokens - len(sys_tokens)
            prompt = sys_tokens + (body + trailing)[-keep_tail:]
        else:
            prompt = (body + trailing)[-max_prompt_tokens:]
    return prompt
