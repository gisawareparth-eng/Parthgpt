"""DiLoCo inner training worker for free cloud GPUs (1x T4, 2x T4 DDP, or CPU).

What this file does and where it fits:
Step 3 of building Parth GPT!
This is the script you run inside each free cloud notebook (Kaggle 2x T4,
Google Colab 1x T4, AWS SageMaker Studio Lab, Lightning AI).

How one DiLoCo round works for a worker:
1. Download the shared master brain (`round_N.pt`) from Hugging Face.
2. Download ONLY this worker's assigned data shards (so Kaggle and Colab don't
   study the exact same pages).
3. Train locally for ~500 optimizer steps using AdamW + float16 GradScaler (safe
   for NVIDIA T4 GPUs), using `torchrun` DDP if 2 GPUs are present.
4. Save a recovery checkpoint every 100 steps so if a free notebook disconnects,
   re-running the exact same command picks up where it left off.
5. Upload the updated weights to `checkpoints/workers/round_N/<worker_id>.pt`
   for `diloco_merge.py` to blend into `round_(N+1).pt`.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from parthgpt.config import ModelConfig, get_preset
from parthgpt.data import PackedShardDataset, ShardDataIterator, assign_shards_for_worker
from parthgpt.hf_sync import (
    HubSync,
    dataset_file_path,
    dataset_manifest_path,
    master_ckpt_path,
    master_latest_path,
    sha256_file,
    worker_ckpt_path,
)
from parthgpt.model import ParthGPT


def _make_grad_scaler(device_type: str, enabled: bool) -> Any:
    """Create a GradScaler compatible across PyTorch 2.1 through 2.6+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device_type, enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _has_native_bf16_tensor_cores(device: Optional[torch.device] = None) -> bool:
    """Return True only on Ampere+ GPUs (compute capability >= 8.0) with native BF16 Tensor Cores.

    In PyTorch 2.x, `torch.cuda.is_bf16_supported()` defaults `including_emulation=True`,
    returning True on Turing GPUs like NVIDIA T4 (SM 7.5) via slow software emulation
    (~3.4k tok/s instead of ~15k+ tok/s on FP16 Tensor Cores + Memory-Efficient SDPA).
    Checking `major >= 8` guarantees T4/P100 use `fp16` + `GradScaler` while Ampere+ use `bf16`.
    """
    if not torch.cuda.is_available():
        return False
    try:
        target = (
            device
            if (device is not None and device.type == "cuda")
            else torch.cuda.current_device()
        )
        major, _ = torch.cuda.get_device_capability(target)
        return major >= 8 and bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _resolve_precision(
    requested: str,
    device_type: str,
    device: Optional[torch.device] = None,
) -> tuple[str, torch.dtype, bool]:
    """Pick fp16 / bf16 / fp32 safely based on hardware.

    NVIDIA T4 (Turing, compute capability 7.5) lacks native bfloat16 Tensor Cores,
    so `auto` chooses float16 + GradScaler on T4 and bfloat16 on Ampere+ (A100/L4).
    """
    if device_type != "cuda":
        return "fp32", torch.float32, False

    if requested == "auto":
        if _has_native_bf16_tensor_cores(device):
            return "bf16", torch.bfloat16, True
        return "fp16", torch.float16, True

    if requested == "fp16":
        return "fp16", torch.float16, True
    if requested == "bf16":
        return "bf16", torch.bfloat16, True
    if requested == "fp32":
        return "fp32", torch.float32, False
    raise ValueError(f"Unsupported precision '{requested}'.")


def compute_lr(
    global_step: int,
    local_step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    inner_warmup_steps: int,
) -> float:
    """Global cosine decay across outer rounds + brief per-round inner warmup.

    Why a short per-round warmup?
    Every DiLoCo round starts with a fresh inner AdamW optimizer (zeroed momentum
    moments). Warming up over the first ~25 local steps prevents noisy early
    AdamW steps before the variance estimate stabilizes.
    """
    progress = min(1.0, max(0.0, global_step / max(1, total_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    base_lr = min_lr + (max_lr - min_lr) * cosine

    if inner_warmup_steps > 0 and local_step < inner_warmup_steps:
        warmup_factor = float(local_step + 1) / float(inner_warmup_steps)
        return base_lr * warmup_factor
    return base_lr


def _all_tensors_finite(state_dict: dict[str, torch.Tensor]) -> bool:
    for tensor in state_dict.values():
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            return False
    return True


def _setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    """Initialize DDP when launched under `torchrun`, otherwise run single-process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    has_cuda = torch.cuda.is_available()
    is_ddp = world_size > 1

    if is_ddp:
        backend = "nccl" if has_cuda else "gloo"
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        if not dist.is_initialized():
            init_kwargs: dict[str, Any] = {
                "backend": backend,
                "timeout": timedelta(minutes=30),
            }
            if has_cuda:
                init_kwargs["device_id"] = device
            try:
                dist.init_process_group(**init_kwargs)
            except TypeError:
                init_kwargs.pop("device_id", None)
                dist.init_process_group(**init_kwargs)
    else:
        device = torch.device("cuda:0" if has_cuda else "cpu")

    return is_ddp, rank, local_rank, world_size, device


def _init_master_round_zero(
    hub: HubSync,
    preset: str,
    vocab_size: Optional[int],
    seq_len: int,
    tokenizer_sha256: str,
    seed: int,
    work_dir: Path,
) -> int:
    """Create and upload round_0000.pt + latest.json from a deterministic random seed."""
    torch.manual_seed(seed)
    overrides: dict[str, Any] = {"max_seq_len": seq_len}
    if vocab_size is not None:
        overrides["vocab_size"] = vocab_size
    cfg = get_preset(preset, **overrides)
    model = ParthGPT(cfg)
    cpu_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}

    ckpt_path = work_dir / "round_0000.pt"
    try:
        ckpt = {
            "round": 0,
            "model_config": cfg.to_dict(),
            "model_state": cpu_state,
            "outer_momentum_state": None,
            "tokenizer_sha256": tokenizer_sha256,
            "total_tokens_seen": 0,
            "history": [],
        }
        torch.save(ckpt, ckpt_path)
        hub.upload_file(ckpt_path, master_ckpt_path(0), commit_message="Initialize Parth GPT round_0000")
        hub.write_json(
            master_latest_path(),
            {
                "latest_round": 0,
                "checkpoint": master_ckpt_path(0),
                "tokenizer_sha256": tokenizer_sha256,
                "model_config": cfg.to_dict(),
                "total_tokens_seen": 0,
            },
            work_dir=work_dir,
            commit_message="Point latest.json to round_0000",
        )
    finally:
        try:
            ckpt_path.unlink(missing_ok=True)
        except OSError:
            pass
    print(
        f"[train_worker] Initialized round_0000 ({preset}, "
        f"{model.num_parameters():,} params, sha256={tokenizer_sha256[:12]}...)."
    )
    return 0


def run_worker(
    *,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    dataset_name: str = "tinystories",
    worker_id: str = "worker_0",
    worker_index: int = 0,
    num_workers: int = 1,
    shards: Optional[str] = None,
    shards_per_worker: int = 1,
    round_idx: Optional[int] = None,
    init_round_zero: bool = False,
    preset: str = "base",
    inner_steps: int = 500,
    total_rounds: int = 20,
    seq_len: Optional[int] = None,
    micro_batch_size: int = 16,
    effective_batch_tokens: int = 65536,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    inner_warmup_steps: int = 25,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    precision: str = "auto",
    grad_checkpointing: bool = False,
    save_every: int = 100,
    log_every: int = 10,
    work_dir: str | Path = "work",
    seed: int = 42,
    push_on_interrupt: bool = False,
    stop_after_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Run one DiLoCo worker round (supports single GPU, 2x T4 DDP, and CPU)."""
    is_ddp, rank, local_rank, world_size, device = _setup_distributed()
    is_main = rank == 0
    device_type = device.type
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

    hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)
    prec_name, amp_dtype, use_amp = _resolve_precision(precision, device_type, device=device)

    dataset: Optional[PackedShardDataset] = None
    master_local: Optional[Path] = None
    recovery_path: Optional[Path] = None
    worker_local: Optional[Path] = None
    local_shard_paths: list[Path] = []
    uploaded = False
    try:
        # 1. Read dataset manifest so we know the exact vocab size, tokenizer hash, and shards
        manifest_local = work_path / f"manifest_{dataset_name}_r{rank}.json"
        if is_main:
            hub.download_file(dataset_manifest_path(dataset_name), manifest_local)
        if is_ddp:
            dist.barrier()
            if not is_main:
                hub.download_file(dataset_manifest_path(dataset_name), manifest_local)
        import json

        with open(manifest_local, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        manifest_tok_sha = manifest["tokenizer_sha256"]
        manifest_vocab = int(manifest["vocab_size"])

        # 2. Resolve which master round we are starting from (or initialize round 0)
        if is_main and not hub.file_exists(master_latest_path()):
            if not init_round_zero:
                raise FileNotFoundError(
                    "Master checkpoint latest.json not found on hub. "
                    "Pass --init-round-zero on your first worker run to create round_0000.pt."
                )
            init_seq_len = seq_len if seq_len is not None else get_preset(preset).max_seq_len
            _init_master_round_zero(
                hub=hub,
                preset=preset,
                vocab_size=manifest_vocab,
                seq_len=init_seq_len,
                tokenizer_sha256=manifest_tok_sha,
                seed=seed,
                work_dir=work_path,
            )
        if is_ddp:
            dist.barrier()

        if round_idx is None:
            latest_info = hub.read_json(master_latest_path(), work_dir=work_path)
            target_round = int(latest_info["latest_round"])
        else:
            target_round = round_idx

        master_local = work_path / f"master_r{target_round:04d}.pt"
        if is_main and not master_local.is_file():
            hub.download_file(master_ckpt_path(target_round), master_local)
        if is_ddp:
            dist.barrier()
            if not is_main and not master_local.is_file():
                hub.download_file(master_ckpt_path(target_round), master_local)

        master_ckpt = torch.load(master_local, map_location="cpu", weights_only=False)
        if master_ckpt.get("tokenizer_sha256") != manifest_tok_sha:
            raise ValueError(
                "Tokenizer mismatch between master checkpoint and dataset manifest! "
                f"ckpt={master_ckpt.get('tokenizer_sha256')} vs data={manifest_tok_sha}"
            )

        cfg = ModelConfig.from_dict(master_ckpt["model_config"])
        active_seq_len = seq_len if seq_len is not None else cfg.max_seq_len
        if active_seq_len > cfg.max_seq_len:
            raise ValueError(f"--seq-len ({active_seq_len}) exceeds model max_seq_len ({cfg.max_seq_len}).")

        # 3. Determine which data shards this worker will study
        all_shard_names = [s["filename"] for s in manifest["train_shards"]]
        if shards:
            chosen_shards = []
            for item in shards.split(","):
                item = item.strip()
                if item.isdigit():
                    chosen_shards.append(all_shard_names[int(item) % len(all_shard_names)])
                else:
                    chosen_shards.append(item)
        else:
            chosen_shards = assign_shards_for_worker(
                all_shard_names,
                round_idx=target_round,
                worker_index=worker_index,
                num_workers=num_workers,
                shards_per_worker=shards_per_worker,
            )

        shard_dir = work_path / "shards" / dataset_name
        shard_dir.mkdir(parents=True, exist_ok=True)
        local_shard_paths: list[Path] = []
        for sname in chosen_shards:
            sp = shard_dir / sname
            if is_main and not sp.is_file():
                hub.download_file(dataset_file_path(dataset_name, sname), sp)
            local_shard_paths.append(sp)
        if is_ddp:
            dist.barrier()
            if not is_main:
                for sname, sp in zip(chosen_shards, local_shard_paths):
                    if not sp.is_file():
                        hub.download_file(dataset_file_path(dataset_name, sname), sp)

        # Verify SHA-256 of downloaded shards against manifest
        shard_meta_map = {s["filename"]: s for s in manifest["train_shards"]}
        for sname, sp in zip(chosen_shards, local_shard_paths):
            expected_sha = shard_meta_map.get(sname, {}).get("sha256")
            if expected_sha and sha256_file(sp) != expected_sha:
                raise RuntimeError(f"Corrupted shard checksum for {sp}")

        # 4. Build model, optimizer, GradScaler, and optional intra-round recovery state
        torch.manual_seed(seed + target_round * 100 + worker_index * 10 + rank)
        model = ParthGPT(cfg).to(device)
        model.load_state_dict(master_ckpt["model_state"], strict=True)
        if grad_checkpointing:
            model.set_gradient_checkpointing(True)

        raw_model = model
        if is_ddp:
            model = DDP(
                model,
                device_ids=[local_rank] if device_type == "cuda" else None,
            )

        optimizer = raw_model.configure_optimizers(
            lr=max_lr, weight_decay=weight_decay, device_type=device_type
        )
        scaler = _make_grad_scaler(
            device_type, enabled=(prec_name == "fp16" and device_type == "cuda")
        )

        # Compute gradient accumulation so 1x T4 and 2x T4 share the SAME effective batch tokens
        tokens_per_micro_all_ranks = micro_batch_size * active_seq_len * world_size
        grad_accum_steps = max(1, effective_batch_tokens // tokens_per_micro_all_ranks)
        actual_tokens_per_step = grad_accum_steps * tokens_per_micro_all_ranks

        recovery_path = work_path / f"recovery_{worker_id}_r{target_round:04d}.pt"
        start_step = 0
        start_micro_step = 0
        tokens_seen = 0
        loss_sum = 0.0

        if recovery_path.is_file():
            rec = torch.load(recovery_path, map_location="cpu", weights_only=False)
            if rec.get("base_round") == target_round and rec.get("worker_id") == worker_id:
                raw_model.load_state_dict(rec["model_state"], strict=True)
                optimizer.load_state_dict(rec["optimizer_state"])
                if "scaler_state" in rec and rec["scaler_state"]:
                    scaler.load_state_dict(rec["scaler_state"])
                start_step = int(rec["local_step"])
                start_micro_step = int(rec["micro_step"])
                tokens_seen = int(rec["tokens_seen"])
                loss_sum = float(rec["loss_sum"])
                if is_main:
                    print(
                        f"[train_worker] Resumed '{worker_id}' round {target_round} "
                        f"from local_step={start_step}/{inner_steps}."
                    )

        dataset = PackedShardDataset(
            local_shard_paths,
            seq_len=active_seq_len,
            rank=rank,
            world_size=world_size,
            seed=seed + target_round * 1000 + worker_index,
        )
        data_iter = ShardDataIterator(
            dataset,
            batch_size=micro_batch_size,
            start_micro_step=start_micro_step,
            seed=seed + target_round * 1000 + worker_index * 37 + rank,
        )

        # Graceful interrupt flag (useful when Kaggle/Colab sends SIGTERM near time limit)
        interrupted = False

        def _handle_signal(signum, frame) -> None:
            nonlocal interrupted
            interrupted = True

        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        if is_main:
            print(
                f"[train_worker] Starting '{worker_id}' | round={target_round} | "
                f"device={device} ({prec_name}) | world_size={world_size} | "
                f"shards={chosen_shards} | accum={grad_accum_steps} "
                f"({actual_tokens_per_step:,} tok/step)",
                flush=True,
            )

        total_schedule_steps = max(1, total_rounds * inner_steps)
        target_end_step = inner_steps
        if stop_after_steps is not None:
            target_end_step = min(inner_steps, start_step + stop_after_steps)

        model.train()
        t0 = time.perf_counter()
        completed_step = start_step

        def save_recovery(step_num: int) -> None:
            if not is_main:
                return
            rec_data = {
                "base_round": target_round,
                "worker_id": worker_id,
                "local_step": step_num,
                "micro_step": data_iter.micro_step,
                "tokens_seen": tokens_seen,
                "loss_sum": loss_sum,
                "model_state": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            }
            tmp_rec = recovery_path.with_suffix(".pt.tmp")
            torch.save(rec_data, tmp_rec)
            os.replace(tmp_rec, recovery_path)

        try:
            for local_step in range(start_step, target_end_step):
                global_step = target_round * inner_steps + local_step
                lr = compute_lr(
                    global_step=global_step,
                    local_step=local_step,
                    total_steps=total_schedule_steps,
                    max_lr=max_lr,
                    min_lr=min_lr,
                    inner_warmup_steps=inner_warmup_steps,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for micro_idx in range(grad_accum_steps):
                    x, y = data_iter.next_batch()
                    x = x.to(device, non_blocking=(device_type == "cuda"))
                    y = y.to(device, non_blocking=(device_type == "cuda"))

                    # Under DDP, skip syncing gradients across GPUs on intermediate micro-steps.
                    # Only synchronize on the final micro-step — huge speedup on 2x T4 PCIe!
                    is_last_micro = micro_idx == (grad_accum_steps - 1)
                    sync_ctx = (
                        model.no_sync()
                        if (is_ddp and not is_last_micro)
                        else contextlib.nullcontext()
                    )

                    with sync_ctx:
                        with torch.amp.autocast(
                            device_type=device_type, dtype=amp_dtype, enabled=use_amp
                        ):
                            _, loss, _ = model(x, targets=y)
                            assert loss is not None
                            scaled_loss = loss / grad_accum_steps

                        if scaler.is_enabled():
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    step_loss += float(loss.detach().item()) / grad_accum_steps

                if grad_clip > 0.0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                # Average logged loss across DDP ranks
                if is_ddp:
                    loss_tensor = torch.tensor(step_loss, device=device)
                    dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
                    step_loss = float(loss_tensor.item())

                completed_step = local_step + 1
                tokens_seen += actual_tokens_per_step
                loss_sum += step_loss

                if is_main and (
                    completed_step % log_every == 0 or completed_step == target_end_step
                ):
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    tok_per_s = ((completed_step - start_step) * actual_tokens_per_step) / elapsed
                    scale_info = f" | scale={scaler.get_scale():.0f}" if scaler.is_enabled() else ""
                    print(
                        f"  step {completed_step:4d}/{inner_steps} | loss={step_loss:.4f} | "
                        f"lr={lr:.2e} | {tok_per_s:,.0f} tok/s{scale_info}",
                        flush=True,
                    )

                if save_every > 0 and completed_step % save_every == 0:
                    save_recovery(completed_step)

                if interrupted:
                    if is_main:
                        print(f"[train_worker] Interrupt received at step {completed_step}; saving recovery.")
                    save_recovery(completed_step)
                    break
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

        # Save recovery if stopped early via stop_after_steps (e.g. simulated disconnect)
        if completed_step < inner_steps and not interrupted:
            save_recovery(completed_step)

        mean_loss = loss_sum / max(1, completed_step)
        uploaded = False

        should_push = (completed_step >= inner_steps) or (interrupted and push_on_interrupt)
        if is_main and should_push and completed_step > 0:
            cpu_weights = {
                k: v.detach().cpu().float() for k, v in raw_model.state_dict().items()
            }
            if not _all_tensors_finite(cpu_weights):
                raise RuntimeError("Refusing to upload worker checkpoint containing NaN/Inf weights!")

            worker_local = work_path / f"{worker_id}_r{target_round:04d}.pt"
            payload = {
                "base_round": target_round,
                "worker_id": worker_id,
                "steps_completed": completed_step,
                "target_inner_steps": inner_steps,
                "tokens_seen": tokens_seen,
                "mean_loss": mean_loss,
                "shards_used": chosen_shards,
                "tokenizer_sha256": manifest_tok_sha,
                "model_config": cfg.to_dict(),
                "model_state": cpu_weights,
            }
            torch.save(payload, worker_local)
            remote_dest = worker_ckpt_path(target_round, worker_id)
            hub.upload_file(
                worker_local,
                remote_dest,
                commit_message=f"Worker {worker_id} round {target_round} ({completed_step} steps)",
            )
            uploaded = True
            print(
                f"[train_worker] Uploaded '{worker_id}' -> {remote_dest} "
                f"(steps={completed_step}, mean_loss={mean_loss:.4f})."
            )

        if is_ddp:
            dist.barrier()

        return {
            "round": target_round,
            "worker_id": worker_id,
            "steps_completed": completed_step,
            "tokens_seen": tokens_seen,
            "mean_loss": mean_loss,
            "shards_used": chosen_shards,
            "uploaded": uploaded,
        }
    finally:
        if dataset is not None:
            dataset.close()
        if is_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if is_main and uploaded:
            candidates: list[Path] = [
                p for p in (worker_local, master_local, recovery_path) if p is not None
            ]
            candidates.extend(local_shard_paths)
            candidates.extend(work_path.glob("master_r*.pt"))
            candidates.extend(work_path.glob(f"recovery_{worker_id}_r*.pt"))
            candidates.extend(work_path.glob(f"{worker_id}_r*.pt"))
            for p in candidates:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parth GPT DiLoCo training worker.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="tinystories")
    parser.add_argument("--worker-id", type=str, default="worker_0")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--shards", type=str, default=None, help="Comma-separated shard indices/names.")
    parser.add_argument("--shards-per-worker", type=int, default=1)
    parser.add_argument("--round", type=int, default=None, help="Override master round index.")
    parser.add_argument("--init-round-zero", action="store_true")
    parser.add_argument("--preset", type=str, default="base")
    parser.add_argument("--inner-steps", type=int, default=500)
    parser.add_argument("--total-rounds", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--effective-batch-tokens", type=int, default=65536)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--inner-warmup-steps", type=int, default=25)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--work-dir", type=str, default="work")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-on-interrupt", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_worker(
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
        dataset_name=args.dataset_name,
        worker_id=args.worker_id,
        worker_index=args.worker_index,
        num_workers=args.num_workers,
        shards=args.shards,
        shards_per_worker=args.shards_per_worker,
        round_idx=args.round,
        init_round_zero=args.init_round_zero,
        preset=args.preset,
        inner_steps=args.inner_steps,
        total_rounds=args.total_rounds,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        effective_batch_tokens=args.effective_batch_tokens,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        inner_warmup_steps=args.inner_warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        precision=args.precision,
        grad_checkpointing=args.grad_checkpointing,
        save_every=args.save_every,
        log_every=args.log_every,
        work_dir=args.work_dir,
        seed=args.seed,
        push_on_interrupt=args.push_on_interrupt,
    )


if __name__ == "__main__":
    main()
