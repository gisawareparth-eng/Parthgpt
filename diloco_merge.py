"""Manual DiLoCo Outer Merge & Validation Script (runs on laptop CPU or Colab CPU).

What this file does and where it fits:
Step 4 of building Parth GPT!
After your free cloud notebooks finish training independently on their own shards
for a round, this script brings their work together:

1. Downloads the starting master weights `round_N.pt` and every completed worker
   checkpoint under `checkpoints/workers/round_N/`.
2. Quarantines any corrupted worker (NaN/Inf weights, wrong round, mismatched
   tokenizer, or too few steps) so one broken notebook never ruins the run.
3. Computes the "pseudo-gradient":
     delta = average_over_workers( theta_master - theta_worker_k )
   Think of `delta` as the combined direction all workers agree the model
   should move!
4. Applies an Outer Nesterov Momentum SGD step (the core DiLoCo paper trick!)
   to produce `round_(N+1).pt`. Nesterov momentum speeds up learning across rounds
   just like a ball rolling downhill with momentum.
5. Checks validation loss on `val_000.bin` BEFORE vs AFTER merging and prints a
   sample generation so you can literally watch Parth GPT learn English!
6. Uploads `round_(N+1).pt` and updates `latest.json` so all cloud workers are
   ready for the next round.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import torch
from tokenizers import Tokenizer

from parthgpt.config import ModelConfig
from parthgpt.data import PackedShardDataset
from parthgpt.hf_sync import (
    HubSync,
    dataset_file_path,
    dataset_manifest_path,
    master_ckpt_path,
    master_latest_path,
    tokenizer_remote_path,
    worker_round_prefix,
)
from parthgpt.model import ParthGPT


def _state_is_finite(state: dict[str, torch.Tensor]) -> bool:
    for tensor in state.values():
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            return False
    return True


def _validate_worker(
    worker_ckpt: dict[str, Any],
    expected_round: int,
    expected_config: dict[str, Any],
    expected_tok_sha: str,
    min_steps: int,
) -> Optional[str]:
    """Return None if worker is healthy, or a human-readable quarantine reason."""
    if int(worker_ckpt.get("base_round", -1)) != expected_round:
        return f"base_round={worker_ckpt.get('base_round')} != expected {expected_round}"
    if worker_ckpt.get("tokenizer_sha256") != expected_tok_sha:
        return "tokenizer_sha256 mismatch"
    if worker_ckpt.get("model_config") != expected_config:
        return "model_config mismatch"
    steps = int(worker_ckpt.get("steps_completed", 0))
    if steps < min_steps:
        return f"steps_completed={steps} < min_steps={min_steps}"
    state = worker_ckpt.get("model_state")
    if not isinstance(state, dict) or not state:
        return "missing or empty model_state"
    if not _state_is_finite(state):
        return "contains NaN or Inf weights"
    return None


@torch.no_grad()
def evaluate_validation_loss(
    model_cfg: ModelConfig,
    state_dict: dict[str, torch.Tensor],
    val_shard_path: Path,
    eval_batches: int = 16,
    batch_size: int = 4,
    seq_len: Optional[int] = None,
) -> float:
    """Compute pure Cross-Entropy loss on `val_000.bin` (uses CUDA fp16/bf16 when available)."""
    active_seq = seq_len if seq_len is not None else model_cfg.max_seq_len
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    model = ParthGPT(model_cfg)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    with PackedShardDataset([val_shard_path], seq_len=active_seq, seed=12345) as ds:
        n = len(ds)
        num_batches = min(eval_batches, max(1, n // batch_size))
        total_loss = 0.0
        for b in range(num_batches):
            start = (b * batch_size) % n
            indices = [(start + i) % n for i in range(batch_size)]
            x, y = ds.get_batch(indices)
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            total_loss += float(loss.item())
        return total_loss / max(1, num_batches)


def apply_outer_update(
    master_state: dict[str, torch.Tensor],
    worker_states: list[dict[str, torch.Tensor]],
    weights: list[float],
    momentum_state: Optional[dict[str, torch.Tensor]],
    mode: str = "nesterov",
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
) -> tuple[dict[str, torch.Tensor], Optional[dict[str, torch.Tensor]]]:
    """Compute pseudo-gradient and apply DiLoCo outer Nesterov SGD or FedAvg.

    Exact PyTorch Nesterov SGD equations (matching `torch.optim.SGD(..., nesterov=True)`):
      delta   = sum_k w_k * (theta_master - theta_worker_k)
      v_new   = mu * v_old + delta
      theta_1 = theta_master - outer_lr * (delta + mu * v_new)
    """
    if abs(sum(weights) - 1.0) > 1e-5:
        raise ValueError(f"Worker weights must sum to 1.0, got {sum(weights)}")

    new_master: dict[str, torch.Tensor] = {}
    new_momentum: dict[str, torch.Tensor] = {}

    for key, master_tensor in master_state.items():
        if not torch.is_floating_point(master_tensor):
            new_master[key] = master_tensor.clone()
            continue

        m_fp32 = master_tensor.detach().cpu().float()
        # Pseudo-gradient: difference between starting weights and each worker's final weights
        delta = torch.zeros_like(m_fp32)
        for w_state, w_weight in zip(worker_states, weights):
            w_fp32 = w_state[key].detach().cpu().float()
            delta.add_(m_fp32 - w_fp32, alpha=w_weight)

        if mode == "average":
            updated = m_fp32 - delta
        elif mode == "nesterov":
            if momentum_state is not None and key in momentum_state:
                v_prev = momentum_state[key].detach().cpu().float()
            else:
                v_prev = torch.zeros_like(m_fp32)
            v_next = v_prev.mul(outer_momentum).add(delta)
            updated = m_fp32 - outer_lr * (delta + outer_momentum * v_next)
            new_momentum[key] = v_next
        else:
            raise ValueError(f"Unsupported merge mode '{mode}'. Choose 'nesterov' or 'average'.")

        new_master[key] = updated

    return new_master, (new_momentum if mode == "nesterov" else None)


def run_merge(
    *,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    dataset_name: Optional[str] = "tinystories",
    round_idx: Optional[int] = None,
    mode: str = "nesterov",
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    min_steps: int = 1,
    weight_by_steps: bool = False,
    eval_batches: int = 16,
    eval_batch_size: int = 4,
    seq_len: Optional[int] = None,
    sample_prompt: str = "Once upon a time",
    sample_tokens: int = 48,
    abort_on_regression: bool = False,
    wait_for_workers: int = 1,
    wait_timeout_s: int = 0,
    work_dir: str | Path = "merge_work",
) -> dict[str, Any]:
    """Pull worker checkpoints for a round, apply DiLoCo merge, evaluate, and push next master."""
    hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    temp_pt_files: list[Path] = []

    try:
        # 1. Pull starting master checkpoint
        if round_idx is None:
            latest = hub.read_json(master_latest_path(), work_dir=work_path)
            r = int(latest["latest_round"])
        else:
            r = round_idx

        master_local = work_path / f"master_r{r:04d}.pt"
        temp_pt_files.append(master_local)
        hub.download_file(master_ckpt_path(r), master_local)
        master_ckpt = torch.load(master_local, map_location="cpu", weights_only=False)
        master_state: dict[str, torch.Tensor] = master_ckpt["model_state"]
        master_cfg_dict: dict[str, Any] = master_ckpt["model_config"]
        master_cfg = ModelConfig.from_dict(master_cfg_dict)
        tok_sha: str = master_ckpt["tokenizer_sha256"]
        prev_momentum: Optional[dict[str, torch.Tensor]] = master_ckpt.get("outer_momentum_state")

        # 2. Discover and validate all worker checkpoints for round r
        prefix = worker_round_prefix(r)
        t_wait = time.perf_counter()
        worker_files = [f for f in hub.list_files(prefix) if f.endswith(".pt")]
        while len(worker_files) < wait_for_workers and wait_timeout_s > 0:
            if (time.perf_counter() - t_wait) >= wait_timeout_s:
                break
            print(
                f"[diloco_merge] Waiting for {wait_for_workers} workers on round {r} "
                f"(found {len(worker_files)})...",
                flush=True,
            )
            time.sleep(15)
            worker_files = [f for f in hub.list_files(prefix) if f.endswith(".pt")]

        if not worker_files:
            raise RuntimeError(f"No worker checkpoints found under '{prefix}'.")

        valid_workers: list[dict[str, Any]] = []
        quarantined: list[tuple[str, str]] = []

        for wf in worker_files:
            local_wf = work_path / f"r{r:04d}_{Path(wf).name}"
            temp_pt_files.append(local_wf)
            hub.download_file(wf, local_wf)
            try:
                w_ckpt = torch.load(local_wf, map_location="cpu", weights_only=False)
            except Exception as err:
                quarantined.append((wf, f"failed to load: {err}"))
                continue

            reason = _validate_worker(
                w_ckpt,
                expected_round=r,
                expected_config=master_cfg_dict,
                expected_tok_sha=tok_sha,
                min_steps=min_steps,
            )
            if reason is not None:
                quarantined.append((wf, reason))
            else:
                valid_workers.append(w_ckpt)

        for bad_file, reason in quarantined:
            print(f"[diloco_merge] WARNING: Quarantined '{bad_file}' ({reason})")

        if not valid_workers:
            raise RuntimeError(
                f"All {len(worker_files)} worker checkpoint(s) for round {r} failed validation!"
            )

        # 3. Compute worker averaging weights
        if weight_by_steps:
            raw_weights = [float(w["steps_completed"]) for w in valid_workers]
        else:
            raw_weights = [1.0 for _ in valid_workers]
        weight_sum = sum(raw_weights)
        norm_weights = [w / weight_sum for w in raw_weights]

        print(
            f"[diloco_merge] Merging {len(valid_workers)} valid worker(s) for round {r} -> {r + 1} "
            f"(mode={mode}, quarantined={len(quarantined)})..."
        )
        for w, wt in zip(valid_workers, norm_weights):
            print(
                f"  - {w['worker_id']}: steps={w['steps_completed']}, "
                f"tokens={w['tokens_seen']:,}, train_loss={w['mean_loss']:.4f}, weight={wt:.3f}"
            )

        # 4. Apply DiLoCo outer update
        merged_state, next_momentum = apply_outer_update(
            master_state=master_state,
            worker_states=[w["model_state"] for w in valid_workers],
            weights=norm_weights,
            momentum_state=prev_momentum,
            mode=mode,
            outer_lr=outer_lr,
            outer_momentum=outer_momentum,
        )
        if not _state_is_finite(merged_state):
            raise RuntimeError("Merged model weights contain NaN/Inf! Aborting upload.")

        # 5. Optional before/after validation check on val_000.bin + sample generation
        val_before: Optional[float] = None
        val_after: Optional[float] = None
        sample_text: Optional[str] = None

        if dataset_name and eval_batches > 0 and hub.file_exists(dataset_manifest_path(dataset_name)):
            manifest = hub.read_json(dataset_manifest_path(dataset_name), work_dir=work_path)
            val_info = manifest.get("val_shard")
            if val_info:
                val_local = work_path / f"val_{dataset_name}.bin"
                if not val_local.is_file():
                    hub.download_file(dataset_file_path(dataset_name, val_info["filename"]), val_local)
                val_before = evaluate_validation_loss(
                    master_cfg,
                    master_state,
                    val_local,
                    eval_batches=eval_batches,
                    batch_size=eval_batch_size,
                    seq_len=seq_len,
                )
                val_after = evaluate_validation_loss(
                    master_cfg,
                    merged_state,
                    val_local,
                    eval_batches=eval_batches,
                    batch_size=eval_batch_size,
                    seq_len=seq_len,
                )
                print(
                    f"[diloco_merge] Val loss: before={val_before:.4f} (ppl={math.exp(min(20, val_before)):.2f}) "
                    f"-> after={val_after:.4f} (ppl={math.exp(min(20, val_after)):.2f})"
                )
                if abort_on_regression and val_after > val_before * 1.5:
                    raise RuntimeError(
                        f"Validation loss spiked sharply ({val_before:.4f} -> {val_after:.4f}); aborting push."
                    )

        if sample_tokens > 0 and hub.file_exists(tokenizer_remote_path("tokenizer.json")):
            tok_local = work_path / "tokenizer.json"
            if not tok_local.is_file():
                hub.download_file(tokenizer_remote_path("tokenizer.json"), tok_local)
            tokenizer = Tokenizer.from_file(str(tok_local))
            prompt_ids = tokenizer.encode(sample_prompt).ids
            if prompt_ids:
                use_cuda = torch.cuda.is_available()
                gen_dev = torch.device("cuda:0" if use_cuda else "cpu")
                eval_model = ParthGPT(master_cfg)
                eval_model.load_state_dict(merged_state, strict=True)
                if use_cuda:
                    eval_model = eval_model.half()
                eval_model = eval_model.to(gen_dev)
                out_ids = eval_model.generate(
                    torch.tensor([prompt_ids], dtype=torch.long, device=gen_dev),
                    max_new_tokens=sample_tokens,
                    temperature=0.8,
                    top_k=40,
                )[0].tolist()
                sample_text = tokenizer.decode(out_ids, skip_special_tokens=True)
                print(f"[diloco_merge] Sample generation:\n  \"{sample_text}\"", flush=True)

        # 6. Guard against rolling back a newer master pushed concurrently (e.g., by TPU)
        if hub.file_exists(master_latest_path()):
            live_latest = hub.read_json(master_latest_path(), work_dir=work_path)
            live_round = int(live_latest.get("latest_round", r))
            if live_round > r:
                print(
                    f"[diloco_merge] Notice: Hub master is already at round {live_round} (> {r}). "
                    "Skipping push so newer progress is never overwritten.",
                    flush=True,
                )
                return {
                    "merged_from": r,
                    "new_round": live_round,
                    "valid_workers": [w["worker_id"] for w in valid_workers],
                    "quarantined": quarantined,
                    "val_loss_before": val_before,
                    "val_loss_after": val_after,
                    "total_tokens_seen": int(live_latest.get("total_tokens_seen", 0)),
                    "sample_text": sample_text,
                    "skipped_stale_push": True,
                }

        # Save and upload round_(r+1).pt + latest.json
        next_round = r + 1
        round_tokens = sum(int(w["tokens_seen"]) for w in valid_workers)
        total_tokens = int(master_ckpt.get("total_tokens_seen", 0)) + round_tokens
        history = list(master_ckpt.get("history", []))
        history.append(
            {
                "round": next_round,
                "merged_from_round": r,
                "workers": [w["worker_id"] for w in valid_workers],
                "quarantined": [q[0] for q in quarantined],
                "round_tokens": round_tokens,
                "total_tokens_seen": total_tokens,
                "val_loss_before": val_before,
                "val_loss_after": val_after,
                "mode": mode,
            }
        )

        next_ckpt_local = work_path / f"round_{next_round:04d}.pt"
        temp_pt_files.append(next_ckpt_local)
        torch.save(
            {
                "round": next_round,
                "model_config": master_cfg_dict,
                "model_state": merged_state,
                "outer_momentum_state": next_momentum,
                "tokenizer_sha256": tok_sha,
                "total_tokens_seen": total_tokens,
                "history": history,
            },
            next_ckpt_local,
        )
        hub.upload_file(
            next_ckpt_local,
            master_ckpt_path(next_round),
            commit_message=f"DiLoCo merge round {r} -> {next_round} ({len(valid_workers)} workers)",
        )
        hub.write_json(
            master_latest_path(),
            {
                "latest_round": next_round,
                "checkpoint": master_ckpt_path(next_round),
                "tokenizer_sha256": tok_sha,
                "model_config": master_cfg_dict,
                "total_tokens_seen": total_tokens,
                "val_loss": val_after,
            },
            work_dir=work_path,
            commit_message=f"Advance latest.json to round_{next_round:04d}",
        )
        print(f"[diloco_merge] Pushed master round_{next_round:04d}.pt (total_tokens={total_tokens:,}).")

        return {
            "merged_from": r,
            "new_round": next_round,
            "valid_workers": [w["worker_id"] for w in valid_workers],
            "quarantined": quarantined,
            "val_loss_before": val_before,
            "val_loss_after": val_after,
            "total_tokens_seen": total_tokens,
            "sample_text": sample_text,
        }
    finally:
        for p in temp_pt_files:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge DiLoCo worker checkpoints via Outer Nesterov SGD.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="tinystories")
    parser.add_argument("--round", type=int, default=None, help="Round index to merge (defaults to latest).")
    parser.add_argument("--mode", choices=["nesterov", "average"], default="nesterov")
    parser.add_argument("--outer-lr", type=float, default=0.7)
    parser.add_argument("--outer-momentum", type=float, default=0.9)
    parser.add_argument("--min-steps", type=int, default=1)
    parser.add_argument("--weight-by-steps", action="store_true")
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--sample-prompt", type=str, default="Once upon a time")
    parser.add_argument("--sample-tokens", type=int, default=48)
    parser.add_argument("--abort-on-regression", action="store_true")
    parser.add_argument(
        "--wait-for-workers",
        type=int,
        default=1,
        help="Wait until at least N worker checkpoints exist before merging.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=int,
        default=0,
        help="Max seconds to wait for --wait-for-workers (0 = don't wait).",
    )
    parser.add_argument("--work-dir", type=str, default="merge_work")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_merge(
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
        dataset_name=args.dataset_name,
        round_idx=args.round,
        mode=args.mode,
        outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum,
        min_steps=args.min_steps,
        weight_by_steps=args.weight_by_steps,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        seq_len=args.seq_len,
        sample_prompt=args.sample_prompt,
        sample_tokens=args.sample_tokens,
        abort_on_regression=args.abort_on_regression,
        wait_for_workers=args.wait_for_workers,
        wait_timeout_s=args.wait_timeout,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()
