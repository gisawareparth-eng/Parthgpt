# Turnkey Kaggle Playbook — Parth GPT (1-Day Max-Quality TPU Track · Jan 26 Exhibition)

Everything runs cleanly on **1 single Kaggle account** — and finishes the full **125.9M `medium` (Max Quality, ~4B tokens)** model **in 1 day (~6–8 hours total)** using Kaggle's free **`TPU VM v5e-8`** (`20 hrs/week`)!

Ready-to-import notebooks are in [`notebooks/`](notebooks/):
1. [`notebooks/00_setup_tokenizer_and_data.ipynb`](notebooks/00_setup_tokenizer_and_data.ipynb) — **CPU** (~2 hrs once): Train 16K tokenizer + upload 4B `cosmopedia` shards.
2. [`notebooks/01_pretrain_tpu_v5e8.ipynb`](notebooks/01_pretrain_tpu_v5e8.ipynb) — **`TPU VM v5e-8`** (~3–5 hrs): Pretrain **125.9M `medium`** on ~3.93B tokens in `bfloat16` across 8 TPU v5e chips.
3. [`notebooks/02_distill_and_sft.ipynb`](notebooks/02_distill_and_sft.ipynb) — **`GPU T4 x2`** (~25 min): Distill 5,000 unique Q&As from **DeepSeek Flash v4.1 (`deepseek-flash`)** + `custom_identity.txt` + `smol-smoltalk`, then run SFT.
4. [`notebooks/03_exhibition_live_chat.ipynb`](notebooks/03_exhibition_live_chat.ipynb) — **`GPU T4`** (~2 min): Launch live public `https://xxxx.gradio.live` exhibition chat UI!

*(Fallback: [`notebooks/01b_pretrain_gpu_2xt4.ipynb`](notebooks/01b_pretrain_gpu_2xt4.ipynb) runs GPU DiLoCo across Kaggle `GPU T4 x2`, Google Colab, and Studio Lab if TPU quota is ever unavailable.)*

---

## One-Time Setup (5 Minutes)

1. Create a **free private Hugging Face repo** (e.g. `YOUR_HF_USER/parth-gpt-hub`) and a **Write** `HF_TOKEN` at `huggingface.co/settings/tokens`.
2. Push `d:\Parthgpt` to GitHub.
3. On Kaggle, open a notebook → **Settings → Internet: ON** → **Add-ons → Secrets**:
   - Add `HF_TOKEN` (all notebooks)
   - Add `DEEPSEEK_API_KEY` (for Notebook 02)
4. Click **File → Import Notebook** and upload the `.ipynb` files from `notebooks/` (just update `HF_REPO` and `GIT_REPO` at the top of the cell!).

---

## 1-Day Timeline Summary (Single Kaggle Account)

| Stage | Notebook & Accelerator | Time | Output on Hugging Face |
| :--- | :--- | :---: | :--- |
| **Step 0** | `00_setup_tokenizer_and_data.ipynb` (**CPU**) | ~2 hrs | `tokenizer/` + 80× `cosmopedia` shards (4B tok) |
| **Step 1** | `01_pretrain_tpu_v5e8.ipynb` (**`TPU VM v5e-8`**) | **~3–5 hrs** | `checkpoints/master/round_0001..0015.pt` |
| **Step 2** | `02_distill_and_sft.ipynb` (**`GPU T4 x2`**) | ~25 min | `data/sft/sft_dataset.jsonl` + `checkpoints/sft/parthgpt_sft.pt` |
| **Step 3** | `03_exhibition_live_chat.ipynb` (**`GPU T4`**) | ~2 min | Live public `gradio.live` exhibition URL |

---

## Quick CLI Reference (If Running Code Cells Manually)

### Step 1 — 1-Day `TPU VM v5e-8` Pretraining
```bash
python train_worker_tpu.py \
  --hf-repo YOUR_HF_USER/parth-gpt-hub \
  --dataset-name cosmopedia \
  --preset medium \
  --init-round-zero \
  --total-steps 15000 \
  --save-every 1000 \
  --seq-len 1024 --micro-batch-size 16 --grad-accum 2
```
*(If a Kaggle session hits its 9-hour limit or disconnects, re-running the exact same command resumes automatically from the last uploaded `round_XXXX.pt`. If a Kaggle `torch_xla` build hits an SDPA issue, add `--math-attention`.)*

### Step 2 — Max-Power `deepseek-flash` Distillation + SFT (`GPU T4 x2`)
```bash
python distill_data.py \
  --base-url "https://api.deepseek.com/v1" \
  --model "deepseek-flash" \
  --custom-identity-file custom_identity.txt \
  --identity-copies 10 \
  --distill-samples 5000 \
  --hf-chat-dataset "HuggingFaceTB/smol-smoltalk" \
  --hf-chat-samples 5000 \
  --concurrency 12 \
  --resume \
  --hf-repo YOUR_HF_USER/parth-gpt-hub

torchrun --standalone --nproc_per_node=2 sft.py \
  --hf-repo YOUR_HF_USER/parth-gpt-hub \
  --epochs 3 --batch-size 4 --grad-accum 4 --lr 1e-4 --grad-checkpointing
```

### Step 3 — Jan 26 Exhibition Demo (`GPU T4`)
```bash
# Launches the custom Parth GPT Exhibition Web UI + public trycloudflare.com HTTPS link!
python serve_kaggle.py --hf-repo YOUR_HF_USER/parth-gpt-hub --tunnel

# Optional Gradio fallback:
# pip install -q gradio
# python serve_kaggle.py --hf-repo YOUR_HF_USER/parth-gpt-hub --gradio --share
```
