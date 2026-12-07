"""Hugging Face Hub (and local offline mirror) synchronization utilities.

What this file does and where it fits:
Because free cloud notebooks (Kaggle, Colab, Studio Lab, Lightning AI) cannot
talk directly to each other over fast private cables, they coordinate through a
single private Hugging Face repository — like a shared cloud hard drive for:
  - tokenizer/                 (the custom BPE vocabulary files)
  - data/<dataset>/            (manifest.json + packed uint16 .bin shards)
  - checkpoints/master/        (round_XXXX.pt + latest.json)
  - checkpoints/workers/round_XXXX/<worker_id>.pt

This file also supports a `local_hub_dir` mode that mirrors the exact same
folder structure on your own hard drive, so we can run full multi-worker DiLoCo
tests completely offline without touching the internet.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

# Disable Hugging Face's Xet storage client by default: inside multi-process
# Kaggle/Docker containers (`torchrun`), `hf_xet` can deadlock at "reconstructing file: 0%".
# Standard HTTPS downloads are rock-solid and take ~1-2s per 100 MB shard on Kaggle.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

T = TypeVar("T")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 checksum of a file (used to catch corrupted downloads)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_remote(remote_path: str) -> str:
    """Convert any backslashes to forward slashes and strip leading slashes."""
    return remote_path.replace("\\", "/").lstrip("/")


def _retry(fn: Callable[[], T], attempts: int = 4, base_delay: float = 2.0) -> T:
    """Retry transient network calls with exponential backoff (2s, 4s, 8s)."""
    last_err: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as err:
            last_err = err
            if attempt == attempts:
                break
            wait = base_delay * (2 ** (attempt - 1))
            print(f"[hf_sync] Attempt {attempt}/{attempts} failed ({err}); retrying in {wait:.1f}s...")
            time.sleep(wait)
    assert last_err is not None
    raise last_err


# --- Standardized Repository Paths ---

def tokenizer_remote_path(filename: str) -> str:
    return f"tokenizer/{filename}"


def dataset_manifest_path(dataset_name: str) -> str:
    return f"data/{dataset_name}/manifest.json"


def dataset_file_path(dataset_name: str, filename: str) -> str:
    return f"data/{dataset_name}/{filename}"


def master_ckpt_path(round_idx: int) -> str:
    return f"checkpoints/master/round_{round_idx:04d}.pt"


def master_latest_path() -> str:
    return "checkpoints/master/latest.json"


def worker_ckpt_path(round_idx: int, worker_id: str) -> str:
    return f"checkpoints/workers/round_{round_idx:04d}/{worker_id}.pt"


def worker_round_prefix(round_idx: int) -> str:
    return f"checkpoints/workers/round_{round_idx:04d}/"


def sft_data_remote_path(filename: str = "sft_dataset.jsonl") -> str:
    return f"data/sft/{filename}"


def sft_ckpt_remote_path(filename: str = "parthgpt_sft.pt") -> str:
    return f"checkpoints/sft/{filename}"


class HubSync:
    """Unified file sync client for either Hugging Face Hub or a local folder."""

    def __init__(
        self,
        repo_id: Optional[str] = None,
        local_hub_dir: Optional[str | Path] = None,
        token: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        if bool(repo_id) == bool(local_hub_dir):
            raise ValueError(
                "Provide exactly one of `repo_id` (Hugging Face Hub) or `local_hub_dir` (offline test folder)."
            )

        self.repo_id = repo_id
        self.local_hub_dir = Path(local_hub_dir).resolve() if local_hub_dir else None
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        if self.local_hub_dir is not None:
            self.local_hub_dir.mkdir(parents=True, exist_ok=True)
            self._api = None
        else:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token)

    @property
    def is_local(self) -> bool:
        return self.local_hub_dir is not None

    def _local_target(self, remote_path: str) -> Path:
        assert self.local_hub_dir is not None
        rel = _normalize_remote(remote_path)
        return self.local_hub_dir.joinpath(*rel.split("/"))

    def ensure_repo_exists(self, private: bool = True) -> None:
        """Create the Hugging Face model repo if it doesn't exist yet."""
        if self.is_local:
            assert self.local_hub_dir is not None
            self.local_hub_dir.mkdir(parents=True, exist_ok=True)
            return
        assert self._api is not None and self.repo_id is not None
        _retry(
            lambda: self._api.create_repo(
                repo_id=self.repo_id, repo_type="model", private=private, exist_ok=True
            )
        )

    def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        commit_message: Optional[str] = None,
    ) -> None:
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {src}")
        rel = _normalize_remote(remote_path)

        if self.is_local:
            dst = self._local_target(rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary sibling file then os.replace() for atomic updates
            tmp = dst.parent / f".tmp_{uuid.uuid4().hex}_{dst.name}"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return

        assert self._api is not None and self.repo_id is not None
        msg = commit_message or f"Upload {rel}"
        _retry(
            lambda: self._api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=rel,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=msg,
            )
        )

    def download_file(
        self,
        remote_path: str,
        local_path: Optional[str | Path] = None,
    ) -> Path:
        rel = _normalize_remote(remote_path)

        if self.is_local:
            src = self._local_target(rel)
            if not src.is_file():
                raise FileNotFoundError(f"Remote file not found in local hub: {rel}")
            if local_path is None:
                return src
            dst = Path(local_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() != dst.resolve():
                tmp = dst.parent / f".tmp_{uuid.uuid4().hex}_{dst.name}"
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            return dst

        from huggingface_hub import hf_hub_download

        assert self.repo_id is not None
        downloaded = _retry(
            lambda: hf_hub_download(
                repo_id=self.repo_id,
                filename=rel,
                repo_type="model",
                token=self.token,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )
        )
        cached_path = Path(downloaded)
        if local_path is None:
            return cached_path
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{uuid.uuid4().hex}_{dst.name}"
        shutil.copy2(cached_path, tmp)
        os.replace(tmp, dst)
        # Evict multi-GB .pt/.bin cache blobs immediately after copying so Kaggle's 20 GB disk never fills.
        if dst.suffix in {".pt", ".bin"}:
            try:
                blob = cached_path.resolve()
                cached_path.unlink(missing_ok=True)
                if blob != dst.resolve() and "blobs" in blob.parts:
                    blob.unlink(missing_ok=True)
            except OSError:
                pass
        return dst

    def list_files(self, prefix: str = "") -> list[str]:
        norm_prefix = _normalize_remote(prefix)

        if self.is_local:
            assert self.local_hub_dir is not None
            files: list[str] = []
            for p in self.local_hub_dir.rglob("*"):
                if p.is_file() and not p.name.startswith(".tmp_"):
                    rel = p.relative_to(self.local_hub_dir).as_posix()
                    if not norm_prefix or rel.startswith(norm_prefix):
                        files.append(rel)
            return sorted(files)

        assert self._api is not None and self.repo_id is not None
        all_files: list[str] = _retry(
            lambda: self._api.list_repo_files(repo_id=self.repo_id, repo_type="model")
        )
        if not norm_prefix:
            return sorted(all_files)
        return sorted(f for f in all_files if f.startswith(norm_prefix))

    def file_exists(self, remote_path: str) -> bool:
        rel = _normalize_remote(remote_path)
        if self.is_local:
            return self._local_target(rel).is_file()
        assert self._api is not None and self.repo_id is not None
        return _retry(
            lambda: self._api.file_exists(
                repo_id=self.repo_id, filename=rel, repo_type="model"
            )
        )

    def read_json(self, remote_path: str, work_dir: Optional[str | Path] = None) -> dict[str, Any]:
        target = Path(work_dir) / Path(_normalize_remote(remote_path)).name if work_dir else None
        local = self.download_file(remote_path, local_path=target)
        with open(local, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_json(
        self,
        remote_path: str,
        data: dict[str, Any],
        work_dir: Optional[str | Path] = None,
        commit_message: Optional[str] = None,
    ) -> None:
        rel = _normalize_remote(remote_path)
        if work_dir is not None:
            tmp_dir = Path(work_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = tmp_dir / f".tmp_{uuid.uuid4().hex}_{Path(rel).name}"
        else:
            import tempfile

            tmp_dir = Path(tempfile.gettempdir())
            tmp_file = tmp_dir / f"parthgpt_{uuid.uuid4().hex}.json"
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            self.upload_file(tmp_file, rel, commit_message=commit_message)
        finally:
            if tmp_file.exists():
                tmp_file.unlink()
