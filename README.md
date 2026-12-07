# Parth GPT — From-Scratch LLM Across Free Cloud Accelerators

**Parth GPT** is a clean, modular, from-scratch Llama-style decoder-only Transformer (~59M parameters by default) built in pure PyTorch with a **$0 budget**, trained across isolated free cloud GPUs (Kaggle 2× T4, Google Colab T4, AWS SageMaker Studio Lab, Lightning AI) using **Manual DiLoCo** coordinated via a private Hugging Face repository.

> **New to LLMs?** Start by reading [`LEARN.md`](LEARN.md) — every concept and file in this repository is explained in plain English with zero black boxes.

---

## Architecture & Presets

Modern Llama-style components (`parthgpt/model.py`) using Hugging Face's rotate-half RoPE layout (for clean zero-permutation GGUF export in Phase 2):
- **Tokenizer:** Custom 16,384-token Byte-level BPE (`train_tokenizer.py`) with chat special tokens reserved from day 1.
- **Model:** Pre-RMSNorm (FP32 variance), RoPE (FP32 frequencies), Grouped-Query Attention (8 Q / 4 KV heads via PyTorch SDPA), SwiGLU MLP, and tied input/output embeddings.
- **Precision:** Automatic `float16` + `GradScaler` on T4 GPUs, `bfloat16` on Ampere+, and `float32` on CPU.

| Preset | Layers | Hidden (`d_model`) | Heads (`Q/KV`) | SwiGLU FFN | Vocab | Exact Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `nano` | 12 | 512 | 8 / 4 | 1408 | 16,384 | **43,790,848** |
| **`base` (default)** | **16** | **512** | **8 / 4** | **1536** | **16,384** | **58,737,152** |
| `medium` | 18 | 768 | 12 / 4 | 2048 | 16,384 | **125,857,536** |

---

## 1. Local Setup (Windows / Linux / Mac)

```powershell
# Install dependencies into a local Python 3.11 virtual environment using uv
uv sync --python 3.11 --extra dev

# Verify everything works offline on CPU (tokenizer -> shards -> 2 workers -> DiLoCo merge)
uv run pytest -v tests/test_pipeline.py
```

---

## 2. Create Your Free Private Hugging Face Hub

1. Create a free Hugging Face account and create a **private model repository** (e.g., `yourname/parth-gpt-hub`).
2. Create an Access Token with **Write** permission at `huggingface.co/settings/tokens`.
3. Set it in your local shell before running tokenizer/data/merge scripts:
   ```powershell
   $env:HF_TOKEN = "hf_your_write_token_here"
   ```

---

## 3. Step-by-Step Training Workflow

### Step A — Train Tokenizer & Pack Data Once (Laptop CPU)

Start with **TinyStories** (~50M tokens) for a fast end-to-end proof-of-concept before scaling to **FineWeb-Edu** (1B–2B tokens):

```powershell
# 1. Train custom 16K BPE tokenizer (~1-2 min on laptop CPU) and upload to HF
uv run python train_tokenizer.py `
  --dataset tinystories `
  --vocab-size 16384 `
  --sample-mb 150 `
  --hf-repo yourname/parth-gpt-hub

# 2. Pre-tokenize & pack uint16 .bin shards (50M tokens = 100 MB each) and upload
uv run python prepare_data.py `
  --dataset tinystories `
  --dataset-name tinystories `
  --shard-tokens 10000000 `
  --val-tokens 2000000 `
  --max-tokens 60000000 `
  --delete-after-upload `
  --hf-repo yourname/parth-gpt-hub
```

*(When ready to scale to FineWeb-Edu 1B–2B tokens, use `--dataset fineweb-edu --dataset-name fineweb-edu --shard-tokens 50000000 --val-tokens 5000000 --max-tokens 1000000000 --resume --delete-after-upload`.)*

---

### Step B — Launch Parallel Free Cloud Workers (Round 0, 1, 2...)

In each cloud notebook, clone this repo, install `requirements.txt`, and set `HF_TOKEN`:

```bash
git clone <your-repo-url> Parthgpt && cd Parthgpt
pip install -q -r requirements.txt
export HF_TOKEN="hf_your_write_token_here"   # Use Kaggle Secrets / Colab userdata in notebooks!
```

Give each active platform a unique `--worker-id` and `--worker-index` (`0 .. num_workers-1`) so each worker automatically pulls a **disjoint data shard**:

- **Worker 0 — Kaggle (2× NVIDIA T4 16GB via `torchrun` DDP):**
  *(Pass `--init-round-zero` ONLY on your very first worker run to create `round_0000.pt`.)*
  ```bash
  torchrun --standalone --nproc_per_node=2 train_worker.py \
    --hf-repo yourname/parth-gpt-hub \
    --dataset-name tinystories \
    --worker-id kaggle_2xt4 \
    --worker-index 0 --num-workers 3 \
    --init-round-zero \
    --preset base --inner-steps 500 --micro-batch-size 16 --effective-batch-tokens 65536
  ```

- **Worker 1 — Google Colab (1× NVIDIA T4 16GB):**
  ```bash
  python train_worker.py \
    --hf-repo yourname/parth-gpt-hub \
    --dataset-name tinystories \
    --worker-id colab_t4 \
    --worker-index 1 --num-workers 3 \
    --preset base --inner-steps 500 --micro-batch-size 16 --effective-batch-tokens 65536
  ```

- **Worker 2 — AWS SageMaker Studio Lab / Lightning AI (1× GPU):**
  ```bash
  python train_worker.py \
    --hf-repo yourname/parth-gpt-hub \
    --dataset-name tinystories \
    --worker-id studiolab_gpu \
    --worker-index 2 --num-workers 3 \
    --preset base --inner-steps 500 --micro-batch-size 16 --effective-batch-tokens 65536
  ```

> **If a notebook disconnects at step 350/500:** just re-run the exact same command in that session — it automatically resumes from `work/recovery_*.pt`!

---

### Step C — Outer DiLoCo Merge (Laptop CPU)

Once your active workers finish the current round, run on your laptop:

```powershell
uv run python diloco_merge.py `
  --hf-repo yourname/parth-gpt-hub `
  --dataset-name tinystories `
  --mode nesterov --outer-lr 0.7 --outer-momentum 0.9
```

`diloco_merge.py` will:
1. Pull `round_N.pt` and all completed worker checkpoints under `checkpoints/workers/round_N/`.
2. Quarantine any broken/NaN worker automatically.
3. Apply the outer Nesterov momentum update.
4. Print validation loss & perplexity (`before -> after`) on `val_000.bin` plus a live text sample.
5. Push `round_(N+1).pt` and advance `latest.json` so your cloud notebooks can immediately start the next round!

---

## Project Structure

```text
Parthgpt/
├── pyproject.toml        # uv / pip package metadata (Python 3.11+)
├── requirements.txt      # Minimal pip install list for cloud notebooks
├── LEARN.md              # Plain-English guide to every concept in this repo
├── parthgpt/
│   ├── config.py         # ModelConfig presets (nano/base/medium) & special token IDs
│   ├── model.py          # Llama-style Transformer (RoPE, RMSNorm, GQA, SwiGLU, KV-cache)
│   ├── data.py           # Memmap uint16 shard dataset & disjoint worker/rank slicing
│   └── hf_sync.py        # Retry-safe Hugging Face Hub & local mirror sync utilities
├── train_tokenizer.py    # CPU Byte-level BPE tokenizer trainer (16K vocab)
├── prepare_data.py       # Streaming dataset -> uint16 .bin shards + manifest.json
├── train_worker.py       # 1x GPU / torchrun 2x T4 DDP worker (FP16 GradScaler + resume)
├── diloco_merge.py       # Outer DiLoCo Nesterov SGD merge + NaN quarantine + val eval
└── tests/
    └── test_pipeline.py  # Offline end-to-end CPU integration & math verification tests
```
