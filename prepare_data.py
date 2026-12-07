"""Pre-tokenize text datasets into packed `uint16` `.bin` shards (runs once on CPU).

What this file does and where it fits:
Step 2 of building Parth GPT!
Running the tokenizer inside the GPU training loop would waste precious free GPU
minutes. Instead, we run the tokenizer ONCE on CPU and save raw integer arrays:
  [story_1 tokens ..., <|endoftext|>, story_2 tokens ..., <|endoftext|>, ...]

Why `uint16` binary files?
- `uint16` stores integers from 0 to 65,535 using just 2 bytes per token.
- Since our vocabulary is 16,384 (<= 65,535), every token fits cleanly!
- A 50-million-token shard is exactly 100 MB on disk and loads almost instantly
  via OS memory-mapping (`np.memmap`) without filling RAM.

This script also writes a `manifest.json` file tracking every shard's token count,
SHA-256 checksum, and which tokenizer created it so workers never mix mismatched
tokenizers and data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

from parthgpt.config import EOS_TOKEN_ID
from parthgpt.hf_sync import (
    HubSync,
    dataset_file_path,
    dataset_manifest_path,
    sha256_file,
    tokenizer_remote_path,
)


def iter_documents(
    dataset: str,
    local_file: Optional[str | Path] = None,
) -> Iterator[str]:
    """Yield individual documents/stories from Hugging Face `datasets` or a local file."""
    if dataset == "local":
        if not local_file:
            raise ValueError("--local-file is required when --dataset local is selected.")
        path = Path(local_file)
        if not path.is_file():
            raise FileNotFoundError(f"Local file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    yield stripped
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
        raise ValueError(f"Unsupported dataset '{dataset}'.")

    for row in ds:
        text = row.get("text", "")
        if text:
            yield text


def _load_tokenizer(
    tokenizer_dir: str | Path,
    hub: Optional[HubSync],
) -> tuple[Tokenizer, str]:
    """Load `tokenizer.json` locally, or pull it from the hub if missing locally."""
    tok_dir = Path(tokenizer_dir)
    tok_path = tok_dir / "tokenizer.json"
    if not tok_path.is_file():
        if hub is None:
            raise FileNotFoundError(
                f"Tokenizer not found at {tok_path}. Run train_tokenizer.py first or pass --hf-repo."
            )
        tok_dir.mkdir(parents=True, exist_ok=True)
        hub.download_file(tokenizer_remote_path("tokenizer.json"), tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65535:
        raise ValueError(f"vocab_size ({vocab_size}) exceeds uint16 max (65535).")
    return tokenizer, sha256_file(tok_path)


def _flush_shard(
    tokens: list[int],
    out_path: Path,
) -> dict[str, object]:
    """Write an array of token IDs to a `uint16` `.bin` file and return its metadata."""
    arr = np.asarray(tokens, dtype=np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
    return {
        "filename": out_path.name,
        "num_tokens": int(len(arr)),
        "size_bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
    }


def prepare_shards(
    dataset: str = "tinystories",
    dataset_name: Optional[str] = None,
    local_file: Optional[str | Path] = None,
    tokenizer_dir: str | Path = "tokenizer_out",
    output_dir: str | Path = "data",
    shard_tokens: int = 50_000_000,
    val_tokens: int = 5_000_000,
    max_tokens: Optional[int] = 200_000_000,
    batch_size: int = 512,
    resume: bool = False,
    delete_after_upload: bool = False,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
) -> Path:
    """Stream text, tokenize in batches, pack `.bin` shards, and upload manifest."""
    ds_name = dataset_name or dataset
    hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir) if (hf_repo or local_hub_dir) else None
    if hub is not None:
        hub.ensure_repo_exists(private=True)

    tokenizer, tok_sha256 = _load_tokenizer(tokenizer_dir, hub)
    vocab_size = tokenizer.get_vocab_size()

    ds_dir = Path(output_dir) / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    manifest_local = ds_dir / "manifest.json"

    # Resume support: keep existing uploaded shards if manifest already exists
    existing_val: Optional[dict[str, object]] = None
    train_shards: list[dict[str, object]] = []
    skip_tokens = 0
    if resume and hub is not None and hub.file_exists(dataset_manifest_path(ds_name)):
        prev = hub.read_json(dataset_manifest_path(ds_name), work_dir=ds_dir)
        if prev.get("tokenizer_sha256") != tok_sha256:
            raise ValueError("Cannot --resume: tokenizer_sha256 differs from existing manifest!")
        existing_val = prev.get("val_shard")
        train_shards = list(prev.get("train_shards", []))
        if existing_val:
            skip_tokens += int(existing_val["num_tokens"])
        skip_tokens += sum(int(s["num_tokens"]) for s in train_shards)
        print(f"[prepare_data] Resuming '{ds_name}': skipping first {skip_tokens:,} tokens.")

    next_shard_idx = len(train_shards)
    val_meta: Optional[dict[str, object]] = existing_val
    val_done = existing_val is not None

    buffer: list[int] = []
    total_tokens_written = skip_tokens
    skipped_so_far = 0
    doc_batch: list[str] = []

    pbar = tqdm(total=max_tokens, initial=total_tokens_written, unit="tok", desc=f"Packing {ds_name}")

    def emit_shard(chunk: list[int], is_val: bool) -> None:
        nonlocal next_shard_idx, val_meta
        fname = "val_000.bin" if is_val else f"shard_{next_shard_idx:04d}.bin"
        if not is_val:
            next_shard_idx += 1
        shard_path = ds_dir / fname
        meta = _flush_shard(chunk, shard_path)
        if is_val:
            val_meta = meta
        else:
            train_shards.append(meta)

        if hub is not None:
            hub.upload_file(
                shard_path,
                dataset_file_path(ds_name, fname),
                commit_message=f"Upload {ds_name}/{fname} ({meta['num_tokens']} tokens)",
            )
            if delete_after_upload and shard_path.exists():
                shard_path.unlink()

    def process_batch(texts: list[str]) -> bool:
        """Tokenize a batch of documents; return False when max_tokens is reached."""
        nonlocal total_tokens_written, skipped_so_far, val_done, buffer
        encodings = tokenizer.encode_batch(texts)
        for enc in encodings:
            toks = enc.ids + [EOS_TOKEN_ID]

            if skipped_so_far < skip_tokens:
                need_skip = skip_tokens - skipped_so_far
                if len(toks) <= need_skip:
                    skipped_so_far += len(toks)
                    continue
                toks = toks[need_skip:]
                skipped_so_far = skip_tokens

            if max_tokens is not None:
                remaining_budget = max_tokens - total_tokens_written
                if remaining_budget <= 0:
                    return False
                if len(toks) > remaining_budget:
                    toks = toks[:remaining_budget]

            buffer.extend(toks)
            total_tokens_written += len(toks)
            pbar.update(len(toks))

            # First fill validation shard (val_000.bin), then training shards
            while not val_done and len(buffer) >= val_tokens:
                emit_shard(buffer[:val_tokens], is_val=True)
                buffer = buffer[val_tokens:]
                val_done = True

            while val_done and len(buffer) >= shard_tokens:
                emit_shard(buffer[:shard_tokens], is_val=False)
                buffer = buffer[shard_tokens:]

            if max_tokens is not None and total_tokens_written >= max_tokens:
                return False
        return True

    for doc in iter_documents(dataset=dataset, local_file=local_file):
        doc_batch.append(doc)
        if len(doc_batch) >= batch_size:
            keep_going = process_batch(doc_batch)
            doc_batch.clear()
            if not keep_going:
                break

    if doc_batch and (max_tokens is None or total_tokens_written < max_tokens):
        process_batch(doc_batch)
        doc_batch.clear()

    # Flush any remaining tokens so small datasets/tests still produce complete shards
    if not val_done and buffer:
        emit_shard(buffer, is_val=True)
        buffer.clear()
        val_done = True
    elif buffer:
        emit_shard(buffer, is_val=False)
        buffer.clear()

    pbar.close()

    if not train_shards:
        raise RuntimeError(
            f"No training shards produced (total_tokens={total_tokens_written}, val_tokens={val_tokens}). "
            "Increase dataset size or lower --val-tokens / --shard-tokens."
        )

    manifest = {
        "dataset_name": ds_name,
        "source_dataset": dataset,
        "vocab_size": vocab_size,
        "tokenizer_sha256": tok_sha256,
        "eos_token_id": EOS_TOKEN_ID,
        "dtype": "uint16",
        "val_shard": val_meta,
        "train_shards": train_shards,
        "total_train_tokens": sum(int(s["num_tokens"]) for s in train_shards),
    }
    with open(manifest_local, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if hub is not None:
        hub.upload_file(
            manifest_local,
            dataset_manifest_path(ds_name),
            commit_message=f"Update {ds_name}/manifest.json ({manifest['total_train_tokens']} train tokens)",
        )

    print(
        f"[prepare_data] Done! val_tokens={val_meta['num_tokens'] if val_meta else 0:,}, "
        f"train_shards={len(train_shards)}, total_train_tokens={manifest['total_train_tokens']:,}"
    )
    return manifest_local


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-tokenize text into uint16 .bin shards.")
    parser.add_argument(
        "--dataset",
        choices=["tinystories", "fineweb-edu", "cosmopedia", "local"],
        default="tinystories",
    )
    parser.add_argument("--dataset-name", type=str, default=None, help="Folder name under data/.")
    parser.add_argument("--local-file", type=str, default=None, help="Path when --dataset local.")
    parser.add_argument("--tokenizer-dir", type=str, default="tokenizer_out")
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--shard-tokens", type=int, default=50_000_000, help="Tokens per train shard (50M = 100 MB).")
    parser.add_argument("--val-tokens", type=int, default=5_000_000, help="Tokens reserved for val_000.bin.")
    parser.add_argument("--max-tokens", type=int, default=200_000_000, help="Total token budget (None for full).")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--resume", action="store_true", help="Resume from existing hub manifest.")
    parser.add_argument("--delete-after-upload", action="store_true", help="Delete local .bin after upload.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_shards(
        dataset=args.dataset,
        dataset_name=args.dataset_name,
        local_file=args.local_file,
        tokenizer_dir=args.tokenizer_dir,
        output_dir=args.output_dir,
        shard_tokens=args.shard_tokens,
        val_tokens=args.val_tokens,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        resume=args.resume,
        delete_after_upload=args.delete_after_upload,
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
    )


if __name__ == "__main__":
    main()
