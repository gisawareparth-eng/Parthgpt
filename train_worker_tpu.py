"""1-Day Pretraining Script for Kaggle TPU VM v5e-8 (`torch_xla` + `bfloat16`).

What this file does and where it fits:
Enables training the full 125.9M `medium` Parth GPT (4B+ tokens) on ONE Kaggle
account in ~3-5 hours using Kaggle's free `TPU VM v5e-8` (20 hrs/week quota,
8 TPU v5e chips, native bfloat16, 128 GB HBM).

Saves checkpoints in the EXACT same `checkpoints/master/round_XXXX.pt` format
used by `sft.py`, `diloco_merge.py`, and `serve_kaggle.py`, so you can pretrain
on TPU v5e-8 and immediately fine-tune + serve on T4 GPU!

Also includes `--cpu-sim` mode for local offline testing without `torch_xla`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

import torch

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


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def _all_finite(state: dict[str, torch.Tensor]) -> bool:
    for t in state.values():
        if torch.is_floating_point(t) and not torch.isfinite(t).all():
            return False
    return True


def _init_round_zero(
    hub: HubSync,
    preset: str,
    vocab_size: int,
    seq_len: int,
    tokenizer_sha256: str,
    seed: int,
    work_dir: Path,
) -> None:
    torch.manual_seed(seed)
    cfg = get_preset(preset, vocab_size=vocab_size, max_seq_len=seq_len)
    model = ParthGPT(cfg)
    cpu_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    ckpt_path = work_dir / "round_0000.pt"
    try:
        torch.save(
            {
                "round": 0,
                "global_step": 0,
                "model_config": cfg.to_dict(),
                "model_state": cpu_state,
                "outer_momentum_state": None,
                "tokenizer_sha256": tokenizer_sha256,
                "total_tokens_seen": 0,
                "history": [],
            },
            ckpt_path,
        )
        hub.upload_file(ckpt_path, master_ckpt_path(0), commit_message="Initialize TPU round_0000")
        hub.write_json(
            master_latest_path(),
            {
                "latest_round": 0,
                "global_step": 0,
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
    print(f"[train_worker_tpu] Initialized round_0000 ({preset}, {model.num_parameters():,} params).")


def _run_training_core(
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    is_xla: bool,
    xm: Any,
    cfg_dict: dict[str, Any],
) -> dict[str, Any]:
    is_main = rank == 0
    work_path = Path(cfg_dict["work_dir"])
    work_path.mkdir(parents=True, exist_ok=True)

    hub = HubSync(repo_id=cfg_dict.get("hf_repo"), local_hub_dir=cfg_dict.get("local_hub_dir"))
    dataset_name = cfg_dict["dataset_name"]

    def sync_barrier(tag: str) -> None:
        if is_xla and xm is not None and world_size > 1:
            xm.rendezvous(tag)

    # 1. Rank 0 downloads manifest; other TPU cores wait at rendezvous
    manifest_local = work_path / f"manifest_{dataset_name}.json"
    if is_main:
        hub.download_file(dataset_manifest_path(dataset_name), manifest_local)
    sync_barrier("manifest")
    with open(manifest_local, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tok_sha = manifest["tokenizer_sha256"]
    manifest_vocab = int(manifest["vocab_size"])

    # 2. Initialize round_0000 if missing, then load latest master checkpoint
    if is_main and not hub.file_exists(master_latest_path()):
        if not cfg_dict["init_round_zero"]:
            raise FileNotFoundError(
                "latest.json not found on hub. Pass --init-round-zero on first TPU run."
            )
        init_seq = cfg_dict["seq_len"] or get_preset(cfg_dict["preset"]).max_seq_len
        _init_round_zero(
            hub=hub,
            preset=cfg_dict["preset"],
            vocab_size=manifest_vocab,
            seq_len=init_seq,
            tokenizer_sha256=tok_sha,
            seed=cfg_dict["seed"],
            work_dir=work_path,
        )
    sync_barrier("init_round_zero")

    latest_local = work_path / "latest.json"
    if is_main:
        hub.download_file(master_latest_path(), latest_local)
    sync_barrier("read_latest")
    with open(latest_local, "r", encoding="utf-8") as f:
        latest_info = json.load(f)

    current_round = int(latest_info["latest_round"])
    master_local = work_path / f"master_r{current_round:04d}.pt"
    if is_main:
        hub.download_file(master_ckpt_path(current_round), master_local)
    sync_barrier("download_master")

    master_ckpt = torch.load(master_local, map_location="cpu", weights_only=False)
    if master_ckpt.get("tokenizer_sha256") != tok_sha:
        raise ValueError("Tokenizer SHA-256 mismatch between checkpoint and dataset manifest!")

    saved_cfg_dict = dict(master_ckpt["model_config"])
    runtime_cfg = ModelConfig.from_dict(saved_cfg_dict)
    if cfg_dict["math_attention"]:
        runtime_cfg.use_math_attention = True

    active_seq_len = cfg_dict["seq_len"] or runtime_cfg.max_seq_len
    micro_bs = int(cfg_dict["micro_batch_size"])
    grad_accum = int(cfg_dict["grad_accum"])
    tokens_per_step = micro_bs * active_seq_len * grad_accum * world_size
    total_steps = int(cfg_dict["total_steps"])

    total_tokens_seen = int(master_ckpt.get("total_tokens_seen", 0))
    if "global_step" in master_ckpt:
        start_global_step = int(master_ckpt["global_step"])
    elif total_tokens_seen > 0:
        # Seamless handoff from GPU DiLoCo checkpoints (which track total_tokens_seen & round).
        start_global_step = min(max(0, total_steps - 1), total_tokens_seen // max(1, tokens_per_step))
    else:
        start_global_step = 0
    history = list(master_ckpt.get("history", []))

    # 3. Download shards on rank 0 (use all shards in save_as_master mode, or worker slice in worker_mode)
    all_shard_names = [s["filename"] for s in manifest["train_shards"]]
    if cfg_dict["save_as_master"]:
        chosen_shards = all_shard_names
    else:
        chosen_shards = assign_shards_for_worker(
            all_shard_names,
            round_idx=current_round,
            worker_index=cfg_dict["worker_index"],
            num_workers=cfg_dict["num_workers"],
            shards_per_worker=cfg_dict["shards_per_worker"],
        )

    shard_dir = work_path / "shards" / dataset_name
    shard_dir.mkdir(parents=True, exist_ok=True)
    local_shard_paths: list[Path] = []
    for sname in chosen_shards:
        sp = shard_dir / sname
        if is_main and not sp.is_file():
            hub.download_file(dataset_file_path(dataset_name, sname), sp)
        local_shard_paths.append(sp)
    sync_barrier("download_shards")

    shard_meta_map = {s["filename"]: s for s in manifest["train_shards"]}
    if is_main:
        for sname, sp in zip(chosen_shards, local_shard_paths):
            expected_sha = shard_meta_map.get(sname, {}).get("sha256")
            if expected_sha and sha256_file(sp) != expected_sha:
                raise RuntimeError(f"Corrupted shard checksum: {sp}")

    # 4. Build model & optimizer (bfloat16 on TPU v5e-8, float32 in CPU sim)
    torch.manual_seed(cfg_dict["seed"] + rank)
    model = ParthGPT(runtime_cfg)
    model.load_state_dict(master_ckpt["model_state"], strict=True)
    del master_ckpt
    sync_barrier("master_loaded")
    if is_main:
        try:
            master_local.unlink(missing_ok=True)
        except OSError:
            pass
    if is_xla:
        model = model.to(dtype=torch.bfloat16)
    model = model.to(device)
    model.train()

    optimizer = model.configure_optimizers(
        lr=cfg_dict["max_lr"],
        weight_decay=cfg_dict["weight_decay"],
        device_type="cpu",  # AdamW fused CUDA is not used on XLA/CPU
    )

    save_every = int(cfg_dict["save_every"])
    log_every = int(cfg_dict["log_every"])

    if start_global_step >= total_steps:
        if is_main:
            print(f"[train_worker_tpu] Already at global_step={start_global_step} >= total_steps={total_steps}.")
        return {
            "round": current_round,
            "global_step": start_global_step,
            "total_tokens_seen": total_tokens_seen,
            "final_loss": None,
        }

    dataset = PackedShardDataset(
        local_shard_paths,
        seq_len=active_seq_len,
        rank=rank,
        world_size=world_size,
        seed=cfg_dict["seed"] + current_round * 101,
    )

    try:
        data_iter = ShardDataIterator(
            dataset,
            batch_size=micro_bs,
            start_micro_step=start_global_step * grad_accum,
            seed=cfg_dict["seed"] + rank * 37,
        )

        if is_main:
            mode_label = "TPU-XLA (bfloat16)" if is_xla else "CPU-SIM (float32)"
            print(
                f"[train_worker_tpu] Starting {mode_label} | world_size={world_size} | "
                f"preset={cfg_dict['preset']} | round={current_round} | "
                f"step {start_global_step} -> {total_steps} | {tokens_per_step:,} tok/step"
            )

        t0 = time.perf_counter()
        last_loss = 0.0
        loss_acc = 0.0
        steps_since_save = 0

        def _save_checkpoint(step_done: int, mean_window_loss: float) -> None:
            nonlocal current_round
            # Pull tensors back to CPU FP32 cleanly (on rank 0 after XLA step)
            if is_xla and xm is not None:
                xm.mark_step()
            sync_barrier(f"pre_save_{step_done}")
            if not is_main:
                sync_barrier(f"post_save_{step_done}")
                return

            cpu_weights = {
                k: v.detach().cpu().float() for k, v in model.state_dict().items()
            }
            if not _all_finite(cpu_weights):
                raise RuntimeError("Non-finite weights encountered; aborting checkpoint upload!")

            if cfg_dict["save_as_master"]:
                live_latest_round = current_round
                if hub.file_exists(master_latest_path()):
                    live_latest = hub.read_json(master_latest_path(), work_dir=work_path)
                    live_latest_round = max(current_round, int(live_latest.get("latest_round", current_round)))
                next_round = live_latest_round + 1
                history.append(
                    {
                        "round": next_round,
                        "global_step": step_done,
                        "total_tokens_seen": total_tokens_seen,
                        "train_loss": mean_window_loss,
                        "backend": "tpu_v5e8" if is_xla else "cpu_sim",
                    }
                )
                ckpt_file = work_path / f"round_{next_round:04d}.pt"
                try:
                    torch.save(
                        {
                            "round": next_round,
                            "global_step": step_done,
                            "model_config": saved_cfg_dict,
                            "model_state": cpu_weights,
                            "outer_momentum_state": None,
                            "tokenizer_sha256": tok_sha,
                            "total_tokens_seen": total_tokens_seen,
                            "history": history,
                        },
                        ckpt_file,
                    )
                    hub.upload_file(
                        ckpt_file,
                        master_ckpt_path(next_round),
                        commit_message=f"TPU checkpoint round_{next_round:04d} (step {step_done})",
                    )
                    hub.write_json(
                        master_latest_path(),
                        {
                            "latest_round": next_round,
                            "global_step": step_done,
                            "checkpoint": master_ckpt_path(next_round),
                            "tokenizer_sha256": tok_sha,
                            "model_config": saved_cfg_dict,
                            "total_tokens_seen": total_tokens_seen,
                        },
                        work_dir=work_path,
                        commit_message=f"Advance latest.json to round_{next_round:04d}",
                    )
                    current_round = next_round
                    print(
                        f"[train_worker_tpu] Uploaded master round_{next_round:04d}.pt "
                        f"(step={step_done}, tokens={total_tokens_seen:,}, loss={mean_window_loss:.4f})."
                    )
                finally:
                    try:
                        ckpt_file.unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                worker_file = work_path / f"{cfg_dict['worker_id']}_r{current_round:04d}.pt"
                try:
                    torch.save(
                        {
                            "base_round": current_round,
                            "worker_id": cfg_dict["worker_id"],
                            "steps_completed": steps_since_save,
                            "tokens_seen": steps_since_save * tokens_per_step,
                            "mean_loss": mean_window_loss,
                            "shards_used": chosen_shards,
                            "tokenizer_sha256": tok_sha,
                            "model_config": saved_cfg_dict,
                            "model_state": cpu_weights,
                        },
                        worker_file,
                    )
                    hub.upload_file(
                        worker_file,
                        worker_ckpt_path(current_round, cfg_dict["worker_id"]),
                        commit_message=f"TPU worker {cfg_dict['worker_id']} round {current_round}",
                    )
                finally:
                    try:
                        worker_file.unlink(missing_ok=True)
                    except OSError:
                        pass

            sync_barrier(f"post_save_{step_done}")

        logged_loss_count = 0
        for step in range(start_global_step, total_steps):
            lr = _cosine_lr(
                step=step,
                total_steps=total_steps,
                max_lr=cfg_dict["max_lr"],
                min_lr=cfg_dict["min_lr"],
                warmup_steps=cfg_dict["warmup_steps"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum_t: Optional[torch.Tensor] = None

            for _ in range(grad_accum):
                x, y = data_iter.next_batch()
                x = x.to(device)
                y = y.to(device)

                autocast_ctx = (
                    torch.autocast("xla", dtype=torch.bfloat16)
                    if is_xla
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    _, loss, _ = model(x, targets=y)
                    assert loss is not None
                    scaled_loss = loss / grad_accum
                scaled_loss.backward()
                if is_xla and xm is not None and grad_accum > 1:
                    xm.mark_step()
                step_t = scaled_loss.detach()
                loss_accum_t = step_t if loss_accum_t is None else (loss_accum_t + step_t)

            if is_xla and xm is not None:
                xm.reduce_gradients(optimizer)

            if cfg_dict["grad_clip"] > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_dict["grad_clip"])

            if is_xla and xm is not None:
                optimizer.step()
                xm.mark_step()
            else:
                optimizer.step()

            completed = step + 1
            total_tokens_seen += tokens_per_step
            steps_since_save += 1

            need_log = completed % log_every == 0 or completed == total_steps
            need_save = save_every > 0 and (completed % save_every == 0 or completed == total_steps)
            if (not is_xla) or need_log or need_save:
                assert loss_accum_t is not None
                last_loss = float(loss_accum_t.detach().cpu().item())
                loss_acc += last_loss
                logged_loss_count += 1

            if is_main and need_log:
                elapsed = max(1e-6, time.perf_counter() - t0)
                tok_s = ((completed - start_global_step) * tokens_per_step) / elapsed
                print(
                    f"  step {completed:5d}/{total_steps} | loss={last_loss:.4f} | "
                    f"lr={lr:.2e} | {tok_s:,.0f} tok/s",
                    flush=True,
                )

            if need_save:
                mean_w = loss_acc / max(1, logged_loss_count)
                _save_checkpoint(completed, mean_w)
                loss_acc = 0.0
                logged_loss_count = 0
                steps_since_save = 0

        return {
            "round": current_round,
            "global_step": total_steps,
            "total_tokens_seen": total_tokens_seen,
            "final_loss": last_loss,
        }
    finally:
        dataset.close()


def _prepare_tpu_env() -> dict[str, str]:
    """Clear conflicting Kaggle single-host TPU variables before importing torch_xla."""
    for key in ("TPU_PROCESS_ADDRESSES", "CLOUD_TPU_TASK_ID", "XRT_TPU_CONFIG", "TPU_NAME"):
        os.environ.pop(key, None)
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("TPU_", "PJRT_", "XLA_"))
    }


def _tpu_mp_fn(index: int, cfg_dict: dict[str, Any]) -> None:
    import torch_xla
    import torch_xla.core.xla_model as xm

    device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    try:
        import torch_xla.runtime as xr

        rank = int(xr.global_ordinal())
        world_size = int(xr.world_size())
    except Exception:
        rank = xm.get_ordinal()
        world_size = xm.xrt_world_size()
    _run_training_core(
        rank=rank,
        world_size=world_size,
        device=device,
        is_xla=True,
        xm=xm,
        cfg_dict=cfg_dict,
    )


def run_tpu_cpu_sim(
    *,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    dataset_name: str = "tinystories",
    preset: str = "tiny_test",
    init_round_zero: bool = False,
    total_steps: int = 12,
    save_every: int = 6,
    log_every: int = 6,
    seq_len: Optional[int] = 32,
    micro_batch_size: int = 4,
    grad_accum: int = 2,
    max_lr: float = 3e-3,
    min_lr: float = 3e-4,
    warmup_steps: int = 2,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    math_attention: bool = True,
    save_as_master: bool = True,
    worker_id: str = "tpu_sim",
    worker_index: int = 0,
    num_workers: int = 1,
    shards_per_worker: int = 1,
    work_dir: str | Path = "tpu_work",
    seed: int = 42,
) -> dict[str, Any]:
    """Run the TPU training loop on CPU (for local offline verification)."""
    cfg_dict = {
        "hf_repo": hf_repo,
        "local_hub_dir": str(local_hub_dir) if local_hub_dir else None,
        "dataset_name": dataset_name,
        "preset": preset,
        "init_round_zero": init_round_zero,
        "total_steps": total_steps,
        "save_every": save_every,
        "log_every": log_every,
        "seq_len": seq_len,
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "max_lr": max_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "math_attention": math_attention,
        "save_as_master": save_as_master,
        "worker_id": worker_id,
        "worker_index": worker_index,
        "num_workers": num_workers,
        "shards_per_worker": shards_per_worker,
        "work_dir": str(work_dir),
        "seed": seed,
    }
    return _run_training_core(
        rank=0,
        world_size=1,
        device=torch.device("cpu"),
        is_xla=False,
        xm=None,
        cfg_dict=cfg_dict,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kaggle TPU VM v5e-8 trainer for Parth GPT.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="cosmopedia")
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--init-round-zero", action="store_true")
    parser.add_argument("--total-steps", type=int, default=15000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--math-attention", action="store_true", help="Use pure matmul attention on XLA.")
    parser.add_argument("--worker-mode", action="store_true", help="Upload to checkpoints/workers/ instead of master.")
    parser.add_argument("--worker-id", type=str, default="tpu_v5e8")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--shards-per-worker", type=int, default=1)
    parser.add_argument("--work-dir", type=str, default="tpu_work")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-sim", action="store_true", help="Run on CPU without torch_xla (for testing).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_dict = {
        "hf_repo": args.hf_repo,
        "local_hub_dir": args.local_hub_dir,
        "dataset_name": args.dataset_name,
        "preset": args.preset,
        "init_round_zero": args.init_round_zero,
        "total_steps": args.total_steps,
        "save_every": args.save_every,
        "log_every": args.log_every,
        "seq_len": args.seq_len,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "max_lr": args.max_lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "math_attention": args.math_attention,
        "save_as_master": not args.worker_mode,
        "worker_id": args.worker_id,
        "worker_index": args.worker_index,
        "num_workers": args.num_workers,
        "shards_per_worker": args.shards_per_worker,
        "work_dir": args.work_dir,
        "seed": args.seed,
    }

    if args.cpu_sim:
        _run_training_core(
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            is_xla=False,
            xm=None,
            cfg_dict=cfg_dict,
        )
        return

    tpu_env = _prepare_tpu_env()
    print(f"[train_worker_tpu] Cleaned TPU/PJRT env: {tpu_env}", flush=True)

    try:
        import torch_xla
    except ImportError as err:
        raise ImportError(
            "torch_xla is required on Kaggle TPU VM v5e-8. Pass --cpu-sim to test locally on CPU."
        ) from err

    if hasattr(torch_xla, "launch"):
        torch_xla.launch(_tpu_mp_fn, args=(cfg_dict,))
    else:
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(_tpu_mp_fn, args=(cfg_dict,), nprocs=None, start_method="fork")


if __name__ == "__main__":
    main()
