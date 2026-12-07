"""Supervised Fine-Tuning (SFT) for Parth GPT (1x GPU, 2x T4 DDP, or CPU).

What this file does and where it fits:
Phase 2 Step 2 — turns your pretrained base brain (`round_XXXX.pt`) into a
conversational assistant (`parthgpt_sft.pt`).

How SFT differs from pretraining:
- Pretraining teaches the model general English and facts from raw text.
- SFT teaches the model the `<|system|> / <|user|> / <|assistant|> / <|end|>` chat
  format, its "Parth GPT" identity, and concise Q&A style.
- Only assistant reply tokens (and `<|end|>`) count toward the loss (`-100`
  masks out user prompts), so the model focuses 100% on generating great answers.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP

from parthgpt.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    STOP_TOKEN_IDS,
    build_inference_prompt_ids,
    encode_sft_example,
)
from parthgpt.config import PAD_TOKEN_ID, ModelConfig
from parthgpt.hf_sync import (
    HubSync,
    master_ckpt_path,
    master_latest_path,
    sft_ckpt_remote_path,
    sft_data_remote_path,
    sha256_file,
    tokenizer_remote_path,
)
from parthgpt.model import ParthGPT
from train_worker import _make_grad_scaler, _resolve_precision, _setup_distributed


def _collate_sft_batch(
    examples: list[tuple[list[int], list[int]]],
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch dynamically to its longest sequence (multiple of 8 for T4 Tensor Cores)."""
    raw_max = max(len(x) for x, _ in examples)
    padded_len = min(max_seq_len, ((raw_max + 7) // 8) * 8)
    padded_len = max(1, padded_len)

    batch_x = torch.full((len(examples), padded_len), PAD_TOKEN_ID, dtype=torch.long)
    batch_y = torch.full((len(examples), padded_len), -100, dtype=torch.long)

    for i, (x_ids, y_ids) in enumerate(examples):
        n = min(len(x_ids), padded_len)
        batch_x[i, :n] = torch.tensor(x_ids[:n], dtype=torch.long)
        batch_y[i, :n] = torch.tensor(y_ids[:n], dtype=torch.long)

    return batch_x, batch_y


def _sft_lr(step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return max_lr * float(step + 1) / float(warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


@torch.no_grad()
def _eval_sft(
    model: ParthGPT,
    val_examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for start in range(0, len(val_examples), batch_size):
        batch = val_examples[start : start + batch_size]
        x, y = _collate_sft_batch(batch, max_seq_len=max_seq_len)
        x = x.to(device)
        y = y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        total_loss += float(loss.item())
        batches += 1
    model.train()
    return total_loss / max(1, batches)


@torch.no_grad()
def _generate_chat_preview(
    model: ParthGPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    model.eval()
    prompt_ids = build_inference_prompt_ids(
        tokenizer,
        [{"role": "user", "content": prompt}],
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        max_prompt_tokens=max(32, model.config.max_seq_len - max_new_tokens),
    )
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _, past_kv = model(tokens, use_cache=True)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float() / 0.7
        probs = torch.softmax(next_logits, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        if next_id in STOP_TOKEN_IDS:
            break
        generated.append(next_id)
        if past_kv is not None and past_kv[0][0].shape[2] >= model.config.max_seq_len:
            break
        next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, _, past_kv = model(next_tok, past_key_values=past_kv, use_cache=True)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def run_sft(
    *,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    sft_file: Optional[str | Path] = None,
    round_idx: Optional[int] = None,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 1e-4,
    min_lr: float = 1e-5,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    max_seq_len: Optional[int] = None,
    val_fraction: float = 0.05,
    precision: str = "auto",
    grad_checkpointing: bool = False,
    output_name: str = "parthgpt_sft.pt",
    work_dir: str | Path = "sft_work",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Supervised Fine-Tuning on the latest pretrained Parth GPT checkpoint."""
    is_ddp, rank, local_rank, world_size, device = _setup_distributed()
    is_main = rank == 0
    device_type = device.type
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    prec_name, amp_dtype, use_amp = _resolve_precision(precision, device_type, device=device)

    hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)

    try:
        # 1. Download base master checkpoint, tokenizer, and SFT dataset
        if round_idx is None:
            latest = hub.read_json(master_latest_path(), work_dir=work_path)
            base_round = int(latest["latest_round"])
        else:
            base_round = round_idx

        master_local = work_path / f"base_r{base_round:04d}.pt"
        tok_local = work_path / "tokenizer.json"
        sft_local = Path(sft_file) if sft_file else (work_path / "sft_dataset.jsonl")

        if is_main:
            hub.download_file(master_ckpt_path(base_round), master_local)
            hub.download_file(tokenizer_remote_path("tokenizer.json"), tok_local)
            if not sft_file:
                hub.download_file(sft_data_remote_path("sft_dataset.jsonl"), sft_local)
        if is_ddp:
            dist.barrier()
            if not is_main:
                hub.download_file(master_ckpt_path(base_round), master_local)
                hub.download_file(tokenizer_remote_path("tokenizer.json"), tok_local)
                if not sft_file:
                    hub.download_file(sft_data_remote_path("sft_dataset.jsonl"), sft_local)

        ckpt = torch.load(master_local, map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(ckpt["model_config"])
        tok_sha = sha256_file(tok_local)
        if ckpt.get("tokenizer_sha256") and ckpt["tokenizer_sha256"] != tok_sha:
            raise ValueError("Tokenizer SHA-256 does not match base checkpoint!")

        tokenizer = Tokenizer.from_file(str(tok_local))
        active_seq_len = min(cfg.max_seq_len, max_seq_len) if max_seq_len else cfg.max_seq_len

        # 2. Load & tokenize SFT examples; drop any degenerate example with zero active labels
        encoded: list[tuple[list[int], list[int]]] = []
        with open(sft_local, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages", [])
                if not msgs:
                    continue
                x_ids, y_ids = encode_sft_example(tokenizer, msgs, max_seq_len=active_seq_len)
                if x_ids and any(lbl != -100 for lbl in y_ids):
                    encoded.append((x_ids, y_ids))

        if not encoded:
            raise RuntimeError("No valid SFT examples remained after tokenization/filtering.")

        rng = random.Random(seed)
        rng.shuffle(encoded)

        val_count = max(1, int(len(encoded) * val_fraction)) if len(encoded) >= 4 else 0
        val_examples = encoded[:val_count] if val_count > 0 else encoded[:1]
        train_examples = encoded[val_count:] if val_count > 0 else encoded

        if is_main:
            print(
                f"[sft] Base round={base_round} | train={len(train_examples)} | "
                f"val={len(val_examples)} | device={device} ({prec_name}) | world_size={world_size}"
            )

        # 3. Initialize model & optimizer
        torch.manual_seed(seed + rank)
        model = ParthGPT(cfg).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        if grad_checkpointing:
            model.set_gradient_checkpointing(True)

        raw_model = model
        if is_ddp:
            model = DDP(model, device_ids=[local_rank] if device_type == "cuda" else None)

        optimizer = raw_model.configure_optimizers(
            lr=lr, weight_decay=weight_decay, device_type=device_type
        )
        scaler = _make_grad_scaler(
            device_type, enabled=(prec_name == "fp16" and device_type == "cuda")
        )

        # Rank-strided training subset so DDP GPUs process disjoint SFT batches
        rank_train = train_examples[rank::world_size]
        if not rank_train:
            rank_train = train_examples

        batches_per_epoch = max(1, (len(rank_train) + batch_size - 1) // batch_size)
        steps_per_epoch = max(1, (batches_per_epoch + grad_accum - 1) // grad_accum)
        total_opt_steps = max(1, epochs * steps_per_epoch)

        epoch_history: list[dict[str, float]] = []
        global_opt_step = 0

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_rng = random.Random(seed + epoch * 97 + rank)
            shuffled = list(rank_train)
            epoch_rng.shuffle(shuffled)

            train_loss_sum = 0.0
            train_batches = 0
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0

            for b_idx in range(0, len(shuffled), batch_size):
                batch = shuffled[b_idx : b_idx + batch_size]
                x, y = _collate_sft_batch(batch, max_seq_len=active_seq_len)
                x = x.to(device, non_blocking=(device_type == "cuda"))
                y = y.to(device, non_blocking=(device_type == "cuda"))

                is_end_of_epoch = (b_idx + batch_size) >= len(shuffled)
                is_step_boundary = ((accum_counter + 1) == grad_accum) or is_end_of_epoch
                sync_ctx = (
                    model.no_sync()
                    if (is_ddp and not is_step_boundary)
                    else contextlib.nullcontext()
                )

                cur_lr = _sft_lr(global_opt_step, total_opt_steps, lr, min_lr)
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

                with sync_ctx:
                    with torch.amp.autocast(
                        device_type=device_type, dtype=amp_dtype, enabled=use_amp
                    ):
                        _, loss, _ = model(x, targets=y)
                        assert loss is not None
                        scale_div = max(1, (accum_counter + 1) if is_end_of_epoch and (accum_counter + 1) < grad_accum else grad_accum)
                        scaled_loss = loss / scale_div

                    if scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                train_loss_sum += float(loss.detach().item())
                train_batches += 1
                accum_counter += 1

                if is_step_boundary:
                    if grad_clip > 0.0:
                        if scaler.is_enabled():
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0
                    global_opt_step += 1

            mean_train_loss = train_loss_sum / max(1, train_batches)
            val_loss = _eval_sft(
                raw_model,
                val_examples,
                batch_size=batch_size,
                max_seq_len=active_seq_len,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
            )
            epoch_history.append(
                {"epoch": float(epoch), "train_loss": mean_train_loss, "val_loss": val_loss}
            )
            if is_main:
                print(
                    f"[sft] Epoch {epoch}/{epochs} | train_loss={mean_train_loss:.4f} | "
                    f"val_loss={val_loss:.4f}"
                )

        # 4. Save & upload SFT checkpoint on rank 0
        if is_main:
            cpu_weights = {
                k: v.detach().cpu().float() for k, v in raw_model.state_dict().items()
            }
            out_local = work_path / output_name
            torch.save(
                {
                    "base_round": base_round,
                    "model_config": cfg.to_dict(),
                    "model_state": cpu_weights,
                    "tokenizer_sha256": tok_sha,
                    "sft_metrics": epoch_history,
                },
                out_local,
            )
            remote_dest = sft_ckpt_remote_path(output_name)
            hub.upload_file(
                out_local,
                remote_dest,
                commit_message=f"Upload SFT checkpoint {output_name} (from round {base_round})",
            )
            print(f"[sft] Uploaded -> {remote_dest}")

            for demo_q in ("Who are you?", "Who built you?", "Explain gravity simply."):
                reply = _generate_chat_preview(raw_model, tokenizer, demo_q, device=device)
                print(f"[sft preview] Q: {demo_q}\n              A: {reply}")

        if is_ddp:
            dist.barrier()

        return {
            "base_round": base_round,
            "epochs": epochs,
            "train_count": len(train_examples),
            "val_count": len(val_examples),
            "history": epoch_history,
            "remote_path": sft_ckpt_remote_path(output_name),
        }
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning (SFT) for Parth GPT.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--sft-file", type=str, default=None)
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--output-name", type=str, default="parthgpt_sft.pt")
    parser.add_argument("--work-dir", type=str, default="sft_work")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sft(
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
        sft_file=args.sft_file,
        round_idx=args.round,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_seq_len=args.max_seq_len,
        val_fraction=args.val_fraction,
        precision=args.precision,
        grad_checkpointing=args.grad_checkpointing,
        output_name=args.output_name,
        work_dir=args.work_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
