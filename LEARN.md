# Learn How Parth GPT Works (Zero Black Boxes)

Welcome! You don't need any prior AI background to understand every single line of code in this project. Think of this guide as a tour inside the engine room of **Parth GPT**.

---

## The Big Picture in 30 Seconds

An LLM (Large Language Model) only does **one** job:

> Given a sequence of words, predict the **next** word.

If you train a neural network to predict the next word across millions of stories and educational articles, it accidentally has to learn grammar, facts, logic, and style to guess accurately.

In this project, we build that system in **4 clear stages**:

1. **Dictionary (`train_tokenizer.py`)**: Turn English text into numbers.
2. **Textbook Packing (`prepare_data.py`)**: Convert a huge dataset into fast binary files called *shards*.
3. **The Brain (`parthgpt/model.py`)**: A 59-million-parameter Transformer that turns numbers into next-word guesses.
4. **Team Study (`train_worker.py` + `diloco_merge.py`)**: Multiple free cloud GPUs study different shards on their own, then blend what they learned together.

---

## Stage 1: Turning Text into Numbers (`train_tokenizer.py`)

Neural networks only do arithmetic (multiplying and adding decimal numbers). They cannot read `"cat"` directly.

- **Character-by-character** (`'c','a','t'`) makes sequences too long and slow.
- **Whole-word dictionaries** get huge (hundreds of thousands of rare words).
- **BPE (Byte-Pair Encoding)** is the sweet spot: it learns the **16,384** most common chunks — whole common words like `" the"`, `" story"`, and pieces of rare words like `"un"`, `"believ"`, `"able"`.
- **Why 16,384 instead of 128,000?** Every token ID has its own lookup vector of 512 numbers. A 16K vocabulary keeps that lookup table small (~8.4M parameters) so most of our 59M budget goes into *thinking layers* instead of memorizing vocabulary!
- **Special tokens (IDs `0`–`7`)**: Even though we start by training on stories, we reserve `<|user|>`, `<|assistant|>`, and `<|end|>` on day 1 so Phase 2 chat fine-tuning fits seamlessly without changing the model's shape.

---

## Stage 2: Packing Books into Binary Shards (`prepare_data.py` + `parthgpt/data.py`)

Once the tokenizer is trained, we run it **once** on your laptop CPU over a dataset (first **TinyStories** to verify everything works fast, then **FineWeb-Edu** for real knowledge).

- We glue documents together separated by `<|endoftext|>` (token ID `0`).
- We save them as raw **`uint16`** numbers (2 bytes per number, max 65,535) in 100 MB chunks called `shard_0000.bin`, `shard_0001.bin`, ...
- We also set aside `val_000.bin` as an **unseen exam paper** — the model never trains on it, so we can fairly test whether each training round actually made the model smarter.
- `parthgpt/data.py` uses **memory-mapping (`np.memmap`)**, which lets Python read small slices straight off disk without loading gigabytes into RAM.

---

## Stage 3: Inside the Neural Network (`parthgpt/model.py`)

This is the exact same family of architecture as Meta's Llama 3 — just scaled to ~59 million parameters (`base` preset: 16 layers, 512 width).

Trace what happens when input tokens `[B, T]` (`B` = batch size, `T` = sequence length) enter `ParthGPT.forward`:

1. **`embed_tokens` (`[B, T] -> [B, T, 512]`)**: Looks up a 512-number "meaning vector" for each token ID.
2. **16 × `TransformerBlock`**: Each layer has two sub-steps:
   - **`GroupedQueryAttention` (Communication step)**: Every token asks *"Which earlier tokens matter to me right now?"* (e.g., `"it"` looks back at `"the dog"`).
     - **Causal Mask**: Token 5 is forbidden from peeking at Token 6 — otherwise it would cheat instead of learning to predict!
     - **RoPE (Rotary Positional Embeddings)**: Rotates Query and Key vectors slightly based on their position (`0, 1, 2...`) so the model knows word order.
     - **GQA (8 Query heads, 4 Key/Value heads)**: Two Query heads share each Key/Value pair, cutting memory in half during laptop chat generation.
   - **`SwiGLUMLP` (Thinking step)**: Each token passes through a gated feed-forward network (`512 -> 1536 -> 512`) to process what Attention gathered and store factual patterns.
   - **Residual Connections (`x = x + ...`) + `RMSNorm`**: Skip connections let gradients flow cleanly through all 16 layers; `RMSNorm` keeps numbers from exploding or vanishing.
3. **`lm_head` (`[B, T, 512] -> [B, T, 16384]`)**: Scores every word in the vocabulary for what comes next. It *shares* the exact same weights as `embed_tokens` (**weight tying**), saving ~8.4M parameters!
4. **Loss (Cross-Entropy)**: Compares the model's guess to the actual next token.
   - Random guessing across 16,384 words gives loss `ln(16384) ≈ 9.70`.
   - As the model learns English, loss drops toward `2.0–3.0` (TinyStories can even reach `~1.5`!).
   - **Perplexity = `exp(loss)`**: Think of perplexity as *"on average, how many words is the model choosing between?"* Random = 16,384; decent small model = ~10–20.

### Why `float16` + `GradScaler` on Free T4 GPUs?
Free Kaggle/Colab T4 GPUs compute `float16` (16-bit half-precision) matrix multiplications ~4× faster than `float32`, **but** `float16` can only hold numbers up to `65,504` and tiny gradients can round to zero.
- **`torch.amp.autocast(float16)`** runs heavy matrix multiplies in fast `float16`.
- **`RMSNorm`, `RoPE`, and `CrossEntropy`** stay in `float32` inside `parthgpt/model.py` so numbers never overflow.
- **`GradScaler`** temporarily multiplies the loss by a large scale factor before `.backward()` so tiny gradients don't underflow to zero, then unscales them before updating weights.

---

## Stage 4: Manual DiLoCo (`train_worker.py` + `diloco_merge.py`)

Normally, training on 4 GPUs requires them to swap gigabytes of gradients **every single step** over fiber-optic cables. Across free notebooks on the internet, that's impossible.

**DiLoCo (Distributed Low-Communication)** solves this beautifully:
1. All workers download the exact same starting brain `round_N.pt` from Hugging Face.
2. Each worker studies a **different data shard** for `500` local steps using AdamW. (If Kaggle has 2× T4 GPUs, `torchrun` runs normal DDP between those two GPUs inside the same machine!)
3. Each worker uploads its finished weights `worker_k.pt` to Hugging Face.
4. On your laptop, `diloco_merge.py` computes the **pseudo-gradient** (how much each worker changed from `round_N.pt`):
   $$\Delta = \frac{1}{K} \sum_{k=1}^{K} (\theta_{\text{master}} - \theta_{\text{worker}_k})$$
   and takes an **Outer Nesterov Momentum SGD** step to build `round_(N+1).pt`.
5. If one free notebook disconnects or explodes (`NaN`), `diloco_merge.py` quarantines it and cleanly merges the healthy workers!

---

## Guided Reading Order

Read the files in this order to master the codebase:
1. `parthgpt/config.py` — See the exact shapes and special token IDs.
2. `parthgpt/model.py` — Read top-to-bottom (`RMSNorm` → `RoPE` → `GroupedQueryAttention` → `SwiGLUMLP` → `ParthGPT`).
3. `train_tokenizer.py` & `prepare_data.py` — See how raw text becomes `uint16` shards.
4. `parthgpt/data.py` — See how `(x, y)` next-token pairs are sliced from shards.
5. `train_worker.py` — See mixed precision (`fp16` + `GradScaler`), gradient accumulation, and DDP `no_sync()`.
6. `diloco_merge.py` — See pseudo-gradients, quarantine checks, and Nesterov momentum.

---

## Quick Hands-On Experiment on Your Laptop CPU

Want to watch the whole lifecycle run in ~15 seconds on your CPU? Run the automated test suite or open a quick Python shell:

```powershell
# Run the full offline end-to-end test suite (tokenizer -> shards -> 2 workers -> merge -> generate)
uv run pytest -v -s tests/test_pipeline.py

# Inspect exact parameter counts for each preset
uv run python -c "from parthgpt import ParthGPT, get_preset; [print(p, f'{ParthGPT(get_preset(p)).num_parameters():,}') for p in ('nano','base','medium')]"
```
