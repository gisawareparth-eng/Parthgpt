"""Memory-mapped binary shard dataset and deterministic worker shard assignment.

What this file does and where it fits:
During pretraining, datasets can have hundreds of millions or billions of tokens.
Instead of loading gigabytes of text into RAM, `prepare_data.py` packs tokens into
raw binary files (`uint16`, 2 bytes per token) called shards.

This file reads those `.bin` shards directly from disk using OS memory-mapping
(`np.memmap`), slices them into fixed-length training examples `(x, y)` where `y`
is `x` shifted right by 1 token (next-token prediction!), and ensures:
1. Different DiLoCo workers read DIFFERENT shards each round (no wasted compute).
2. Under 2x T4 DDP (`torchrun`), GPU 0 and GPU 1 read DISJOINT slices of the data.
3. If a notebook disconnects mid-round and resumes at step 350, it picks up cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def assign_shards_for_worker(
    shard_names: Sequence[str],
    round_idx: int,
    worker_index: int,
    num_workers: int,
    shards_per_worker: int = 1,
) -> list[str]:
    """Deterministically assign disjoint shards to each DiLoCo worker for a given round.

    Each round rotates through the shard list so workers naturally cover the
    entire dataset without overlapping in the same round.
    """
    if not shard_names:
        raise ValueError("shard_names cannot be empty.")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if not (0 <= worker_index < num_workers):
        raise ValueError(
            f"worker_index ({worker_index}) must be in [0, {num_workers - 1}]"
        )

    total = len(shard_names)
    assigned: list[str] = []
    base_offset = round_idx * num_workers * shards_per_worker
    for i in range(shards_per_worker):
        idx = (base_offset + worker_index * shards_per_worker + i) % total
        name = shard_names[idx]
        if name not in assigned:
            assigned.append(name)
    return assigned


class PackedShardDataset(Dataset):
    """Memory-mapped dataset over one or more `uint16` token `.bin` files.

    Each item returns `(x, y)` of shape `[seq_len]`:
      x = tokens[pos : pos + seq_len]
      y = tokens[pos + 1 : pos + seq_len + 1]
    """

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not shard_paths:
            raise ValueError("PackedShardDataset requires at least one shard path.")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")

        self.shard_paths = [Path(p) for p in shard_paths]
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

        self._mmaps: list[np.memmap] = []
        # Store (shard_idx, start_token_offset) for every non-overlapping chunk of length (seq_len + 1)
        all_chunks: list[tuple[int, int]] = []
        block_size = seq_len + 1

        for shard_idx, path in enumerate(self.shard_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Shard file not found: {path}")
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            self._mmaps.append(mm)
            num_blocks = len(mm) // block_size
            for b in range(num_blocks):
                all_chunks.append((shard_idx, b * block_size))

        if not all_chunks:
            raise ValueError(
                f"Shards {self.shard_paths} have fewer than seq_len+1 ({block_size}) tokens."
            )

        # Deterministic shuffle so every epoch/round sees a well-mixed order,
        # then stride by [rank::world_size] so DDP GPUs never read duplicate batches.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_chunks))
        rank_indices = perm[rank::world_size]
        if len(rank_indices) == 0:
            # Fallback if dataset is ultra-tiny in a smoke test with world_size > len(all_chunks)
            rank_indices = perm

        self._chunks: list[tuple[int, int]] = [all_chunks[int(i)] for i in rank_indices]

    def __len__(self) -> int:
        return len(self._chunks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_idx, offset = self._chunks[idx]
        # Copy the small slice into a standard torch.int64 (long) tensor
        block = np.asarray(
            self._mmaps[shard_idx][offset : offset + self.seq_len + 1], dtype=np.int64
        )
        t = torch.from_numpy(block)
        return t[:-1], t[1:]

    def get_batch(self, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack a list of dataset indices into `[B, seq_len]` tensors."""
        xs, ys = zip(*(self[i] for i in indices))
        return torch.stack(xs), torch.stack(ys)

    def close(self) -> None:
        """Explicitly release OS memory-mapped file handles (critical on Windows)."""
        for mm in self._mmaps:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
        self._mmaps.clear()

    def __enter__(self) -> "PackedShardDataset":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ShardDataIterator:
    """Infinite, deterministically resumable micro-batch iterator over PackedShardDataset.

    If training resumes from `start_micro_step`, it jumps straight to that exact
    position in the deterministic stream without re-reading earlier batches.
    """

    def __init__(
        self,
        dataset: PackedShardDataset,
        batch_size: int,
        start_micro_step: int = 0,
        seed: int = 42,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.micro_step = start_micro_step
        self.seed = seed

    def _epoch_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch * 1009)
        return rng.permutation(len(self.dataset))

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.dataset)
        batches_per_epoch = max(1, (n + self.batch_size - 1) // self.batch_size)
        epoch = self.micro_step // batches_per_epoch
        batch_in_epoch = self.micro_step % batches_per_epoch

        order = self._epoch_order(epoch)
        start = batch_in_epoch * self.batch_size
        end = start + self.batch_size

        if end <= len(order):
            picked = [int(i) for i in order[start:end]]
        else:
            # Wrap smoothly across the epoch boundary so batch size is always constant
            picked = [int(i) for i in order[start:]]
            next_order = self._epoch_order(epoch + 1)
            needed = self.batch_size - len(picked)
            while needed > 0:
                take = min(needed, len(next_order))
                picked.extend(int(i) for i in next_order[:take])
                needed -= take

        self.micro_step += 1
        return self.dataset.get_batch(picked)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            yield self.next_batch()
