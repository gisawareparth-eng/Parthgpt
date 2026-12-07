"""Train a custom Byte-level BPE tokenizer for Parth GPT (runs on laptop CPU).

What this file does and where it fits:
Step 1 of building an LLM from scratch!
Computers cannot do math directly on text characters. A tokenizer turns raw text
into integer IDs (for example: "Once upon a time" -> [341, 892, 11, 274]).

Why train our OWN compact 16,384-token dictionary instead of using Llama's 128K?
- Every token ID needs a row of 512 numbers in the embedding table.
- A 128K vocabulary would waste 65 million parameters just on rare words!
- A 16K vocabulary uses only ~8.4M parameters, leaving >50M parameters for the
  actual Transformer reasoning layers, AND fits inside 2 bytes per token (`uint16`).

Run once on your laptop CPU (takes ~1-2 minutes for 150 MB of text), then upload
the resulting `tokenizer/` folder to your private Hugging Face repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator, Optional

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from parthgpt.config import EOS_TOKEN_ID, SPECIAL_TOKENS
from parthgpt.hf_sync import HubSync, sha256_file, tokenizer_remote_path

# GPT-2 / Llama-style regex: splits contractions, words (keeping leading spaces),
# numbers, and punctuation cleanly before BPE merging.
GPT2_PRETOKENIZE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def iter_training_texts(
    dataset: str,
    sample_mb: float,
    local_file: Optional[str | Path] = None,
) -> Iterator[str]:
    """Stream text documents up to `sample_mb` megabytes without loading everything into RAM."""
    max_bytes = int(sample_mb * 1024 * 1024)
    seen_bytes = 0

    if dataset == "local":
        if not local_file:
            raise ValueError("--local-file is required when --dataset local is selected.")
        path = Path(local_file)
        if not path.is_file():
            raise FileNotFoundError(f"Local text file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            batch: list[str] = []
            for line in f:
                if not line.strip():
                    continue
                batch.append(line)
                seen_bytes += len(line.encode("utf-8"))
                if len(batch) >= 256:
                    yield "".join(batch)
                    batch.clear()
                if seen_bytes >= max_bytes:
                    break
            if batch:
                yield "".join(batch)
        return

    from datasets import load_dataset

    if dataset == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    elif dataset == "fineweb-edu":
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
    elif dataset == "cosmopedia":
        ds = load_dataset(
            "HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True
        )
    else:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Choose tinystories, fineweb-edu, cosmopedia, or local."
        )

    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        seen_bytes += len(text.encode("utf-8"))
        yield text
        if seen_bytes >= max_bytes:
            break


def train_bpe_tokenizer(
    dataset: str = "tinystories",
    vocab_size: int = 16384,
    sample_mb: float = 150.0,
    local_file: Optional[str | Path] = None,
    output_dir: str | Path = "tokenizer_out",
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    min_frequency: int = 2,
) -> Path:
    """Train a Byte-level BPE tokenizer, verify special tokens, and save metadata."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build an empty Byte-Level BPE tokenizer pipeline:
    #    - Pre-tokenizer splits text into words/numbers/punctuation, then maps raw UTF-8
    #      bytes to printable symbols so NO character is ever "unknown" (<unk>).
    #    - Decoder reverses the byte mapping back to exact UTF-8 text.
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(GPT2_PRETOKENIZE_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(
        f"[train_tokenizer] Training Byte-BPE (vocab={vocab_size}, "
        f"dataset={dataset}, sample_mb={sample_mb})..."
    )
    tokenizer.train_from_iterator(
        iter_training_texts(dataset=dataset, sample_mb=sample_mb, local_file=local_file),
        trainer=trainer,
    )

    # Verify our fixed special token IDs (0..7) match parthgpt/config.py exactly!
    for expected_id, tok in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(tok)
        if actual_id != expected_id:
            raise RuntimeError(
                f"Special token '{tok}' got ID {actual_id}, expected {expected_id}."
            )

    # 2. Save tokenizer.json + Hugging Face ecosystem config files
    tok_json_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tok_json_path))
    tok_sha256 = sha256_file(tok_json_path)

    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "eos_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "pad_token": "<|pad|>",
        "unk_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1024,
    }
    with open(out_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, indent=2)

    special_tokens_map = {
        "bos_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "eos_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "pad_token": "<|pad|>",
        "unk_token": SPECIAL_TOKENS[EOS_TOKEN_ID],
        "additional_special_tokens": SPECIAL_TOKENS[2:],
    }
    with open(out_dir / "special_tokens_map.json", "w", encoding="utf-8") as f:
        json.dump(special_tokens_map, f, indent=2)

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "dataset": dataset,
        "sample_mb": sample_mb,
        "special_tokens": SPECIAL_TOKENS,
        "sha256": tok_sha256,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 3. Quick human-readable sanity check
    demo_text = "Hello! Parth GPT learns from scratch in PyTorch. 123 + 456 = 579."
    encoded = tokenizer.encode(demo_text)
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    print(f"[train_tokenizer] Saved to {out_dir} | vocab_size={tokenizer.get_vocab_size()}")
    print(f"[train_tokenizer] sha256={tok_sha256[:16]}...")
    print(f"[train_tokenizer] Demo ({len(encoded.ids)} tokens): {encoded.tokens[:12]} ...")
    if decoded != demo_text:
        raise RuntimeError(f"Round-trip decode mismatch!\nExpected: {demo_text}\nGot:      {decoded}")

    # 4. Upload to Hugging Face Hub or local hub mirror if configured
    if hf_repo or local_hub_dir:
        hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)
        hub.ensure_repo_exists(private=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "meta.json"):
            hub.upload_file(
                out_dir / fname,
                tokenizer_remote_path(fname),
                commit_message=f"Upload tokenizer/{fname}",
            )
        print("[train_tokenizer] Uploaded tokenizer files to hub.")

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom Byte-BPE tokenizer for Parth GPT.")
    parser.add_argument(
        "--dataset",
        choices=["tinystories", "fineweb-edu", "cosmopedia", "local"],
        default="tinystories",
        help="Text source to train the tokenizer on.",
    )
    parser.add_argument("--local-file", type=str, default=None, help="Path when --dataset local.")
    parser.add_argument("--vocab-size", type=int, default=16384, help="Target vocabulary size.")
    parser.add_argument("--sample-mb", type=float, default=150.0, help="MB of text to sample.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Min pair frequency for BPE merges.")
    parser.add_argument("--output-dir", type=str, default="tokenizer_out", help="Local output folder.")
    parser.add_argument("--hf-repo", type=str, default=None, help="Private HF repo (user/repo).")
    parser.add_argument("--local-hub-dir", type=str, default=None, help="Offline mirror folder for testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_bpe_tokenizer(
        dataset=args.dataset,
        vocab_size=args.vocab_size,
        sample_mb=args.sample_mb,
        local_file=args.local_file,
        output_dir=args.output_dir,
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
