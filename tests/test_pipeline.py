"""Offline end-to-end tests for Parth GPT (tokenizer, shards, model, DiLoCo merge).

Runs 100% locally on CPU using pytest's `tmp_path` and `--local-hub-dir` so
no internet connection or Hugging Face credentials are needed.
"""

from __future__ import annotations

import json
import math
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

from diloco_merge import run_merge
from distill_data import build_sft_dataset, load_custom_identity_file
from parthgpt.chat_format import build_inference_prompt_ids, encode_sft_example
from parthgpt.config import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    EOS_TOKEN_ID,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN_ID,
    USER_TOKEN_ID,
    ModelConfig,
    get_preset,
)
from parthgpt.data import PackedShardDataset, assign_shards_for_worker
from parthgpt.hf_sync import (
    HubSync,
    master_ckpt_path,
    sft_ckpt_remote_path,
    sft_data_remote_path,
    sha256_file,
    worker_ckpt_path,
)
from parthgpt.model import ParthGPT, RMSNorm
from prepare_data import prepare_shards
from serve_kaggle import DemoChatEngine, ParthGPTChatEngine, create_web_server
from sft import run_sft
from train_tokenizer import train_bpe_tokenizer
from train_worker import run_worker
from train_worker_tpu import run_tpu_cpu_sim


def _write_synthetic_corpus(path: Path, num_docs: int = 400) -> Path:
    """Write a patterned English-like synthetic corpus so loss drops measurably in seconds."""
    templates = [
        "Once upon a time, a little robot named Parth built a bright solar kite in the quiet garden.",
        "Every morning the curious fox counted seven silver stars above the tall green pine tree.",
        "A small blue boat sailed across the calm river while the friendly owl watched from the bridge.",
        "In the science fair, students tested clean algorithms and shared clear notebooks with everyone.",
    ]
    lines = [templates[i % len(templates)] + f" Story number {i % 17}." for i in range(num_docs)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_tokenizer_train_and_roundtrip(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=250)
    tok_dir = tmp_path / "tok_out"
    hub_dir = tmp_path / "local_hub"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=2.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
        min_frequency=2,
    )

    assert (tok_dir / "tokenizer.json").is_file()
    assert (tok_dir / "tokenizer_config.json").is_file()
    assert (tok_dir / "special_tokens_map.json").is_file()
    assert (tok_dir / "meta.json").is_file()
    assert (hub_dir / "tokenizer" / "tokenizer.json").is_file()

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    for idx, special in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(special) == idx

    meta = json.loads((tok_dir / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["sha256"]) == 64
    assert meta["vocab_size"] == tok.get_vocab_size()

    sample = "Once upon a time, Parth tested 123 tokens! <|user|>Hi<|end|>"
    ids = tok.encode(sample).ids
    assert tok.decode(ids, skip_special_tokens=False) == sample


def test_prepare_data_and_shard_dataset(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=400)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=2.0,
        output_dir=tok_dir,
    )

    manifest_path = prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=2000,
        val_tokens=1000,
        max_tokens=7000,
        local_hub_dir=hub_dir,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["val_shard"]["num_tokens"] == 1000
    assert len(manifest["train_shards"]) >= 2

    s0 = data_dir / "synth" / manifest["train_shards"][0]["filename"]
    s1 = data_dir / "synth" / manifest["train_shards"][1]["filename"]

    # Verify (x, y) shift-by-1 alignment and DDP rank disjointness
    with PackedShardDataset([s0, s1], seq_len=32, rank=0, world_size=2, seed=7) as ds0, \
         PackedShardDataset([s0, s1], seq_len=32, rank=1, world_size=2, seed=7) as ds1:
        assert len(ds0) > 0 and len(ds1) > 0
        x0, y0 = ds0[0]
        assert x0.shape == (32,)
        assert y0.shape == (32,)
        assert torch.equal(x0[1:], y0[:-1])
        # Verify rank 0 and rank 1 slices are disjoint
        assert set(ds0._chunks).isdisjoint(set(ds1._chunks))

    # Verify disjoint worker shard assignment across rounds
    names = [s["filename"] for s in manifest["train_shards"]]
    if len(names) >= 2:
        a0 = assign_shards_for_worker(names, round_idx=0, worker_index=0, num_workers=2)
        b0 = assign_shards_for_worker(names, round_idx=0, worker_index=1, num_workers=2)
        assert a0 != b0


def test_model_presets_math_and_kv_cache() -> None:
    # 1. Exact parameter counts for named presets
    assert ParthGPT(get_preset("nano")).num_parameters() == 43_790_848
    assert ParthGPT(get_preset("base")).num_parameters() == 58_737_152
    assert ParthGPT(get_preset("medium")).num_parameters() == 125_857_536

    cfg = get_preset("tiny_test", vocab_size=384, max_seq_len=64, z_loss_weight=1e-4)
    model = ParthGPT(cfg)
    assert model.lm_head.weight is model.embed_tokens.weight

    # 2. RMSNorm FP32 stability on large values (would overflow if squared in fp16)
    norm = RMSNorm(16)
    big_fp16 = torch.full((2, 4, 16), 300.0, dtype=torch.float16)
    norm_out = norm(big_fp16)
    assert norm_out.dtype == torch.float16
    assert torch.isfinite(norm_out).all()

    # 3. Forward/backward gradient flow + pure CE loss in eval()
    torch.manual_seed(0)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    model.train()
    logits_train, loss_train, _ = model(x, targets=y)
    assert loss_train is not None
    expected_init = math.log(cfg.vocab_size)
    assert abs(loss_train.item() - expected_init) < 0.8
    loss_train.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    model.eval()
    with torch.no_grad():
        logits_eval, loss_eval, _ = model(x, targets=y)
        pure_ce = torch.nn.functional.cross_entropy(
            logits_eval.float().view(-1, cfg.vocab_size), y.view(-1)
        )
        assert torch.allclose(loss_eval, pure_ce, atol=1e-6)

        # 4. Exact numerical equivalence: full-sequence forward vs KV-cache prefill + 1-token + multi-token
        full_logits, _, _ = model(x, use_cache=False)

        # Prefill first 10 tokens, decode 1 token, then decode remaining 5 tokens at once
        l_prefill, _, kv = model(x[:, :10], use_cache=True)
        l_step1, _, kv = model(x[:, 10:11], past_key_values=kv, use_cache=True)
        l_tail, _, _ = model(x[:, 11:], past_key_values=kv, use_cache=True)

        cached_logits = torch.cat([l_prefill, l_step1, l_tail], dim=1)
        max_diff = (full_logits - cached_logits).abs().max().item()
        assert max_diff < 1e-5, f"KV-cache mismatch: max_diff={max_diff}"


def test_end_to_end_diloco_two_rounds_and_fault_tolerance(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=500)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"
    work_a = tmp_path / "work_a"
    work_b = tmp_path / "work_b"
    merge_work = tmp_path / "merge_work"

    # 1. Train tiny tokenizer and pack 2 train shards + 1 val shard into local hub
    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=2.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=3000,
        val_tokens=1200,
        max_tokens=8000,
        local_hub_dir=hub_dir,
    )

    # 2. Round 0: worker_a initializes round_0000, stops halfway (step 6/12), then resumes!
    res_a_part = run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_a",
        worker_index=0,
        num_workers=2,
        init_round_zero=True,
        preset="tiny_test",
        inner_steps=12,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=3e-3,
        min_lr=3e-4,
        inner_warmup_steps=2,
        save_every=4,
        log_every=6,
        work_dir=work_a,
        stop_after_steps=6,
    )
    assert res_a_part["steps_completed"] == 6
    assert res_a_part["uploaded"] is False

    res_a_done = run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_a",
        worker_index=0,
        num_workers=2,
        preset="tiny_test",
        inner_steps=12,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=3e-3,
        min_lr=3e-4,
        inner_warmup_steps=2,
        save_every=4,
        log_every=6,
        work_dir=work_a,
    )
    assert res_a_done["steps_completed"] == 12
    assert res_a_done["uploaded"] is True

    res_b_r0 = run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_b",
        worker_index=1,
        num_workers=2,
        preset="tiny_test",
        inner_steps=12,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=3e-3,
        min_lr=3e-4,
        inner_warmup_steps=2,
        save_every=6,
        log_every=6,
        work_dir=work_b,
    )
    assert res_b_r0["uploaded"] is True
    assert res_a_done["shards_used"] != res_b_r0["shards_used"]

    # 3. Inject a corrupted NaN worker into Round 0 to test fault-tolerant quarantine
    ckpt_a_r0 = torch.load(
        hub_dir / worker_ckpt_path(0, "worker_a"), map_location="cpu", weights_only=False
    )
    bad_state = {k: v.clone() for k, v in ckpt_a_r0["model_state"].items()}
    first_key = next(iter(bad_state))
    bad_state[first_key][0, 0] = float("nan")
    bad_payload = dict(ckpt_a_r0)
    bad_payload["worker_id"] = "worker_nan"
    bad_payload["model_state"] = bad_state
    torch.save(bad_payload, hub_dir / worker_ckpt_path(0, "worker_nan"))

    # Capture Round 0 master + healthy workers for exact PyTorch Nesterov SGD cross-check
    master_r0 = torch.load(hub_dir / master_ckpt_path(0), map_location="cpu", weights_only=False)
    ckpt_b_r0 = torch.load(
        hub_dir / worker_ckpt_path(0, "worker_b"), map_location="cpu", weights_only=False
    )

    ref_params = {
        k: v.clone().detach().requires_grad_(True)
        for k, v in master_r0["model_state"].items()
    }
    ref_opt = torch.optim.SGD(list(ref_params.values()), lr=0.7, momentum=0.9, nesterov=True)

    # 4. Merge Round 0 -> Round 1
    merge_r1 = run_merge(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        mode="nesterov",
        outer_lr=0.7,
        outer_momentum=0.9,
        eval_batches=8,
        eval_batch_size=4,
        seq_len=32,
        sample_prompt="Once upon a time",
        sample_tokens=16,
        work_dir=merge_work,
    )
    assert merge_r1["new_round"] == 1
    assert set(merge_r1["valid_workers"]) == {"worker_a", "worker_b"}
    assert len(merge_r1["quarantined"]) == 1
    assert "NaN" in merge_r1["quarantined"][0][1]

    # Verify Round 0->1 math matches PyTorch Nesterov SGD to < 1e-6
    ref_opt.zero_grad()
    for k, p in ref_params.items():
        m = master_r0["model_state"][k]
        p.grad = 0.5 * (m - ckpt_a_r0["model_state"][k]) + 0.5 * (m - ckpt_b_r0["model_state"][k])
    ref_opt.step()

    master_r1 = torch.load(hub_dir / master_ckpt_path(1), map_location="cpu", weights_only=False)
    for k, p in ref_params.items():
        diff = (master_r1["model_state"][k] - p.detach()).abs().max().item()
        assert diff < 1e-6, f"Round 1 Nesterov mismatch on {k}: {diff}"

    # 5. Round 1 workers + Round 1 -> Round 2 merge (tests warm momentum buffer!)
    run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_a",
        worker_index=0,
        num_workers=2,
        preset="tiny_test",
        inner_steps=12,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=3e-3,
        min_lr=3e-4,
        inner_warmup_steps=2,
        save_every=6,
        log_every=6,
        work_dir=work_a,
    )
    run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_b",
        worker_index=1,
        num_workers=2,
        preset="tiny_test",
        inner_steps=12,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=3e-3,
        min_lr=3e-4,
        inner_warmup_steps=2,
        save_every=6,
        log_every=6,
        work_dir=work_b,
    )

    ckpt_a_r1 = torch.load(
        hub_dir / worker_ckpt_path(1, "worker_a"), map_location="cpu", weights_only=False
    )
    ckpt_b_r1 = torch.load(
        hub_dir / worker_ckpt_path(1, "worker_b"), map_location="cpu", weights_only=False
    )

    merge_r2 = run_merge(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        mode="nesterov",
        outer_lr=0.7,
        outer_momentum=0.9,
        eval_batches=8,
        eval_batch_size=4,
        seq_len=32,
        sample_prompt="Once upon a time",
        sample_tokens=16,
        work_dir=merge_work,
    )
    assert merge_r2["new_round"] == 2

    # Verify Round 1->2 warm-momentum Nesterov matches PyTorch SGD to < 1e-6
    ref_opt.zero_grad()
    for k, p in ref_params.items():
        m = master_r1["model_state"][k]
        p.grad = 0.5 * (m - ckpt_a_r1["model_state"][k]) + 0.5 * (m - ckpt_b_r1["model_state"][k])
    ref_opt.step()

    master_r2 = torch.load(hub_dir / master_ckpt_path(2), map_location="cpu", weights_only=False)
    for k, p in ref_params.items():
        diff = (master_r2["model_state"][k] - p.detach()).abs().max().item()
        assert diff < 1e-6, f"Round 2 warm Nesterov mismatch on {k}: {diff}"

    # Verify validation loss clearly improved from initial Round 0 -> Round 2
    val_start = merge_r1["val_loss_before"]
    val_end = merge_r2["val_loss_after"]
    assert val_start is not None and val_end is not None
    assert val_end < val_start, f"Expected val loss to drop: {val_start:.4f} -> {val_end:.4f}"
    assert merge_r2["sample_text"] is not None and len(merge_r2["sample_text"]) > 0


def test_chat_format_and_loss_masking(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=150)
    tok_dir = tmp_path / "tok_out"
    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
    )
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    messages = [
        {"role": "system", "content": "You are Parth GPT."},
        {"role": "user", "content": "Who built you?"},
        {"role": "assistant", "content": "Parth built me."},
    ]
    input_ids, labels = encode_sft_example(tok, messages, max_seq_len=128)
    assert len(input_ids) == len(labels)

    # Locate ASSISTANT_TOKEN_ID in input_ids: everything BEFORE and AT it must have label -100;
    # everything AFTER it (the reply tokens + END_TOKEN_ID) must equal the shifted next token!
    asst_pos = input_ids.index(ASSISTANT_TOKEN_ID)
    assert all(lbl == -100 for lbl in labels[:asst_pos])
    assert labels[asst_pos] != -100
    reply_ids = tok.encode("Parth built me.").ids + [END_TOKEN_ID]
    assert labels[asst_pos : asst_pos + len(reply_ids)] == reply_ids

    # Verify prompt truncation keeps system prompt and latest user message
    long_history = [
        {"role": "user", "content": "First very old question about robots and stars."},
        {"role": "assistant", "content": "First very old answer about robots and stars."},
        {"role": "user", "content": "Latest question?"},
    ]
    prompt_ids = build_inference_prompt_ids(
        tok, long_history, system_prompt="Be concise.", max_prompt_tokens=36
    )
    assert prompt_ids[0] == SYSTEM_TOKEN_ID
    assert prompt_ids[-1] == ASSISTANT_TOKEN_ID
    assert USER_TOKEN_ID in prompt_ids
    assert len(prompt_ids) <= 36


def test_distill_sft_and_kaggle_serve_end_to_end(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=200)
    tok_dir = tmp_path / "tok_out"
    hub_dir = tmp_path / "local_hub"

    # 1. Build tokenizer + Round 0 master checkpoint in local_hub
    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    cfg = get_preset("tiny_test", vocab_size=384, max_seq_len=256)
    torch.manual_seed(11)
    init_model = ParthGPT(cfg)
    hub = HubSync(local_hub_dir=hub_dir)
    r0_local = tmp_path / "round_0000.pt"
    torch.save(
        {
            "round": 0,
            "model_config": cfg.to_dict(),
            "model_state": {k: v.detach().cpu().float() for k, v in init_model.state_dict().items()},
            "outer_momentum_state": None,
            "tokenizer_sha256": tok_sha,
            "total_tokens_seen": 0,
            "history": [],
        },
        r0_local,
    )
    hub.upload_file(r0_local, master_ckpt_path(0))
    hub.write_json(
        "checkpoints/master/latest.json",
        {"latest_round": 0, "checkpoint": master_ckpt_path(0), "tokenizer_sha256": tok_sha},
    )

    # 2. Test custom Q:/A: file loader
    custom_txt = tmp_path / "custom_identity.txt"
    custom_txt.write_text(
        "Q: What is your exhibition date?\nA: My exhibition is on January 26.\n",
        encoding="utf-8",
    )
    loaded_pairs = load_custom_identity_file(custom_txt)
    assert loaded_pairs == [("What is your exhibition date?", "My exhibition is on January 26.")]

    # 3. Spin up a local mock OpenAI/DeepSeek HTTP server & test distill_data + resume
    class _MockHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            resp = {
                "choices": [
                    {"message": {"content": "Parth GPT is built from scratch in PyTorch."}}
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    sft_jsonl = tmp_path / "sft_dataset.jsonl"
    try:
        build_sft_dataset(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-chat",
            custom_identity_file=custom_txt,
            identity_copies=1,
            distill_samples=6,
            concurrency=2,
            output_file=sft_jsonl,
            local_hub_dir=hub_dir,
        )
        # Verify --resume appends additional distilled examples cleanly
        build_sft_dataset(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-chat",
            distill_samples=10,
            concurrency=2,
            output_file=sft_jsonl,
            resume=True,
            local_hub_dir=hub_dir,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert (hub_dir / sft_data_remote_path("sft_dataset.jsonl")).is_file()
    lines = [ln for ln in sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 35

    # 4. Run SFT on CPU for 4 epochs and verify loss drops + checkpoint uploads
    sft_res = run_sft(
        local_hub_dir=hub_dir,
        epochs=4,
        batch_size=8,
        grad_accum=1,
        lr=3e-3,
        min_lr=3e-4,
        work_dir=tmp_path / "sft_work",
    )
    assert (hub_dir / sft_ckpt_remote_path("parthgpt_sft.pt")).is_file()
    history = sft_res["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    # 5. Load ParthGPTChatEngine and verify streaming KV-cache reply
    engine = ParthGPTChatEngine(
        local_hub_dir=hub_dir,
        work_dir=tmp_path / "serve_work",
    )
    streamed = list(
        engine.stream_reply(
            [{"role": "user", "content": "Who are you?"}],
            max_new_tokens=16,
            temperature=0.7,
        )
    )
    assert len(streamed) >= 1
    final_text, final_stats = streamed[-1]
    assert isinstance(final_text, str)
    assert final_stats["tokens_generated"] >= 0
    assert final_stats["tok_per_sec"] >= 0.0


def test_tpu_worker_cpu_sim_math_attn_and_notebooks(tmp_path: Path) -> None:
    # 1. Verify use_math_attention=True matches default SDPA output numerically
    torch.manual_seed(42)
    cfg_sdpa = get_preset("tiny_test", vocab_size=384, max_seq_len=64, use_math_attention=False)
    cfg_math = get_preset("tiny_test", vocab_size=384, max_seq_len=64, use_math_attention=True)
    m_sdpa = ParthGPT(cfg_sdpa)
    m_math = ParthGPT(cfg_math)
    m_math.load_state_dict(m_sdpa.state_dict(), strict=True)
    m_sdpa.eval()
    m_math.eval()

    x = torch.randint(0, 384, (2, 16))
    with torch.no_grad():
        logits_sdpa, _, kv_sdpa = m_sdpa(x[:, :10], use_cache=True)
        logits_math, _, kv_math = m_math(x[:, :10], use_cache=True)
        assert torch.allclose(logits_sdpa, logits_math, atol=1e-5)
        l2_sdpa, _, _ = m_sdpa(x[:, 10:], past_key_values=kv_sdpa, use_cache=True)
        l2_math, _, _ = m_math(x[:, 10:], past_key_values=kv_math, use_cache=True)
        assert torch.allclose(l2_sdpa, l2_math, atol=1e-5)

    # 2. Run train_worker_tpu --cpu-sim across 2 checkpoint rounds (init -> save -> resume)
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=300)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=2000,
        val_tokens=800,
        max_tokens=5000,
        local_hub_dir=hub_dir,
    )

    res1 = run_tpu_cpu_sim(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        preset="tiny_test",
        init_round_zero=True,
        total_steps=6,
        save_every=6,
        log_every=6,
        seq_len=32,
        micro_batch_size=4,
        grad_accum=2,
        work_dir=tmp_path / "tpu_work",
    )
    assert res1["round"] == 1
    assert res1["global_step"] == 6

    res2 = run_tpu_cpu_sim(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        preset="tiny_test",
        init_round_zero=False,
        total_steps=12,
        save_every=6,
        log_every=6,
        seq_len=32,
        micro_batch_size=4,
        grad_accum=2,
        work_dir=tmp_path / "tpu_work",
    )
    assert res2["round"] == 2
    assert res2["global_step"] == 12
    assert res2["final_loss"] < res1["final_loss"]

    # Verify TPU master checkpoint loads cleanly into ParthGPTChatEngine (--use-base)
    engine = ParthGPTChatEngine(
        local_hub_dir=hub_dir,
        use_base=True,
        work_dir=tmp_path / "serve_tpu_base",
    )
    streamed = list(engine.stream_reply([{"role": "user", "content": "Hello"}], max_new_tokens=8))
    assert len(streamed) >= 1

    # 3. Validate all 5 Kaggle notebooks and ensure zero leaked API keys in repo
    repo_root = Path(__file__).resolve().parent.parent
    nb_dir = repo_root / "notebooks"
    expected_nbs = [
        "00_setup_tokenizer_and_data.ipynb",
        "01_pretrain_tpu_v5e8.ipynb",
        "01b_pretrain_gpu_2xt4.ipynb",
        "01c_colab_and_lightning_worker.ipynb",
        "02_distill_and_sft.ipynb",
        "03_exhibition_live_chat.ipynb",
    ]
    for nb_name in expected_nbs:
        nb_path = nb_dir / nb_name
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb_json = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb_json["nbformat"] == 4
        code_cells = [c for c in nb_json["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 1 and all(c["source"] for c in code_cells)

    forbidden_prefix = "sk-" + "di-"
    for ext in ("*.py", "*.ipynb", "*.md", "*.txt"):
        for fpath in repo_root.rglob(ext):
            if ".venv" in fpath.parts or ".pytest_cache" in fpath.parts:
                continue
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            assert forbidden_prefix not in text, f"Secret key prefix found in {fpath}"


def test_exhibition_web_ui_and_sse_streaming() -> None:
    server = create_web_server(DemoChatEngine(delay_s=0.0), host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. GET / serves ui/index.html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Parth GPT" in html
            assert 'href="/chat"' in html

        # 1b. GET /chat serves the dedicated chat page; assets are served
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/chat", timeout=5) as resp:
            assert resp.status == 200
            assert "/api/chat/stream" in resp.read().decode("utf-8")
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/assets/hero-portrait.jpg", timeout=5
        ) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"

        # 2. GET /api/info returns exact architecture & demo metadata
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=5) as resp:
            assert resp.status == 200
            info = json.loads(resp.read().decode("utf-8"))
            assert info["param_count"] == 125_857_536
            assert info["demo_mode"] is True

        # 3. POST /api/chat/stream emits valid SSE events ending in done=True
        payload = json.dumps(
            {
                "messages": [{"role": "user", "content": "Who built you?"}],
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 32,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat/stream",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        events = []
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")
            for block in raw.strip().split("\n\n"):
                for line in block.splitlines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))

        assert len(events) >= 2
        assert events[-1].get("done") is True
        assert events[-1]["tokens_generated"] > 0
        assert "Parth" in events[-1]["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_resolve_precision_t4_fp16_vs_ampere_bf16(monkeypatch) -> None:
    import train_worker

    # Simulate PyTorch 2.x on NVIDIA T4 (SM 7.5): is_bf16_supported() returns True via emulation,
    # so `auto` MUST select native fp16 instead of emulated bf16!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))

    name_t4, dtype_t4, amp_t4 = train_worker._resolve_precision(
        "auto", "cuda", device=torch.device("cuda:0")
    )
    assert (name_t4, dtype_t4, amp_t4) == ("fp16", torch.float16, True)

    # Simulate Ampere+ (A100/L4, SM 8.0+): `auto` selects native bf16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0))
    name_amp, dtype_amp, amp_amp = train_worker._resolve_precision(
        "auto", "cuda", device=torch.device("cuda:0")
    )
    assert (name_amp, dtype_amp, amp_amp) == ("bf16", torch.bfloat16, True)


def test_diloco_stale_master_rollback_guard(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=180)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=2000,
        val_tokens=800,
        max_tokens=4000,
        local_hub_dir=hub_dir,
    )

    run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="worker_a",
        worker_index=0,
        num_workers=1,
        init_round_zero=True,
        preset="tiny_test",
        inner_steps=4,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=1e-3,
        min_lr=1e-4,
        inner_warmup_steps=1,
        save_every=2,
        log_every=2,
        work_dir=tmp_path / "work_a",
    )

    # Simulate another parallel trainer already advancing master latest.json to round 2
    hub = HubSync(local_hub_dir=hub_dir)
    latest_before = hub.read_json("checkpoints/master/latest.json")
    hub.write_json(
        "checkpoints/master/latest.json",
        {**latest_before, "latest_round": 2, "checkpoint": master_ckpt_path(2)},
    )

    # Attempting to push a stale round 0 merge MUST abort push and preserve round 2
    res = run_merge(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        round_idx=0,
        eval_batches=2,
        eval_batch_size=2,
        seq_len=32,
        sample_prompt="Once upon",
        sample_tokens=4,
        work_dir=tmp_path / "merge_work",
    )
    assert res.get("skipped_stale_push") is True
    assert hub.read_json("checkpoints/master/latest.json")["latest_round"] == 2


def test_tpu_resume_from_gpu_merged_checkpoint_step_offset(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=240)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=2000,
        val_tokens=800,
        max_tokens=4000,
        local_hub_dir=hub_dir,
    )

    # Create a simulated GPU-merged round_0001 checkpoint that has total_tokens_seen=1536
    # (equivalent to 6 steps at 256 tok/step) and NO "global_step" field
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    cfg = get_preset("tiny_test", vocab_size=384, max_seq_len=256)
    torch.manual_seed(7)
    init_model = ParthGPT(cfg)
    hub = HubSync(local_hub_dir=hub_dir)
    gpu_ckpt_local = tmp_path / "round_0001.pt"
    torch.save(
        {
            "round": 1,
            "model_config": cfg.to_dict(),
            "model_state": {k: v.detach().cpu().float() for k, v in init_model.state_dict().items()},
            "outer_momentum_state": None,
            "tokenizer_sha256": tok_sha,
            "total_tokens_seen": 1536,
            "history": [],
        },
        gpu_ckpt_local,
    )
    hub.upload_file(gpu_ckpt_local, master_ckpt_path(1))
    hub.write_json(
        "checkpoints/master/latest.json",
        {"latest_round": 1, "checkpoint": master_ckpt_path(1), "tokenizer_sha256": tok_sha},
    )

    res = run_tpu_cpu_sim(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        preset="tiny_test",
        init_round_zero=False,
        total_steps=12,
        save_every=6,
        log_every=6,
        seq_len=32,
        micro_batch_size=4,
        grad_accum=2,
        work_dir=tmp_path / "tpu_work",
    )
    # Derived start_global_step == 1536 // 256 == 6 -> runs steps 7..12 (only 6 steps, 1 save -> round 2)
    assert res["round"] == 2
    assert res["global_step"] == 12
    saved = torch.load(hub_dir / master_ckpt_path(2), map_location="cpu", weights_only=False)
    assert 1536 < saved["total_tokens_seen"] < 1536 + 12 * 256


def test_worker_and_merge_prune_temp_checkpoints(tmp_path: Path) -> None:
    corpus = _write_synthetic_corpus(tmp_path / "corpus.txt", num_docs=180)
    tok_dir = tmp_path / "tok_out"
    data_dir = tmp_path / "data"
    hub_dir = tmp_path / "local_hub"
    work_dir = tmp_path / "worker_work"
    merge_dir = tmp_path / "merge_work"

    train_bpe_tokenizer(
        dataset="local",
        local_file=corpus,
        vocab_size=384,
        sample_mb=1.0,
        output_dir=tok_dir,
        local_hub_dir=hub_dir,
    )
    prepare_shards(
        dataset="local",
        dataset_name="synth",
        local_file=corpus,
        tokenizer_dir=tok_dir,
        output_dir=data_dir,
        shard_tokens=2000,
        val_tokens=800,
        max_tokens=4000,
        local_hub_dir=hub_dir,
    )

    # 1. Early stop (uploaded=False) must keep recovery_*.pt intact for seamless resume
    part = run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="prune_w0",
        worker_index=0,
        num_workers=1,
        init_round_zero=True,
        preset="tiny_test",
        inner_steps=4,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=1e-3,
        min_lr=1e-4,
        inner_warmup_steps=1,
        save_every=2,
        log_every=2,
        work_dir=work_dir,
        stop_after_steps=2,
    )
    assert part["uploaded"] is False
    assert list(work_dir.glob("recovery_*.pt")), "Expected recovery checkpoint to remain after early stop."

    # 2. Completing & uploading round must prune all temporary .pt and shard files in work_dir
    done = run_worker(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        worker_id="prune_w0",
        worker_index=0,
        num_workers=1,
        preset="tiny_test",
        inner_steps=4,
        total_rounds=2,
        seq_len=32,
        micro_batch_size=4,
        effective_batch_tokens=256,
        max_lr=1e-3,
        min_lr=1e-4,
        inner_warmup_steps=1,
        save_every=2,
        log_every=2,
        work_dir=work_dir,
    )
    assert done["uploaded"] is True
    assert list(work_dir.glob("*.pt")) == []
    assert list((work_dir / "shards").rglob("*.bin")) == []

    # 3. Merging round must prune all temporary .pt files in merge_dir while master ckpt exists on hub
    merge_res = run_merge(
        local_hub_dir=hub_dir,
        dataset_name="synth",
        eval_batches=2,
        eval_batch_size=2,
        seq_len=32,
        sample_prompt="Once upon",
        sample_tokens=4,
        work_dir=merge_dir,
    )
    assert merge_res["new_round"] == 1
    assert list(merge_dir.glob("*.pt")) == []
    assert (hub_dir / master_ckpt_path(1)).is_file()


def test_prepare_tpu_env_scrubs_kaggle_conflicts(monkeypatch) -> None:
    import os
    import train_worker_tpu

    monkeypatch.setenv("TPU_PROCESS_ADDRESSES", "local")
    monkeypatch.setenv("CLOUD_TPU_TASK_ID", "0")
    monkeypatch.setenv("XRT_TPU_CONFIG", "localservice;0;localhost:51011")
    monkeypatch.setenv("TPU_NAME", "local")
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0,1,2,3")
    monkeypatch.delenv("PJRT_DEVICE", raising=False)

    cleaned = train_worker_tpu._prepare_tpu_env()

    for bad_key in ("TPU_PROCESS_ADDRESSES", "CLOUD_TPU_TASK_ID", "XRT_TPU_CONFIG", "TPU_NAME"):
        assert bad_key not in os.environ
        assert bad_key not in cleaned
    assert os.environ.get("PJRT_DEVICE") == "TPU"
    assert cleaned.get("TPU_VISIBLE_CHIPS") == "0,1,2,3"




