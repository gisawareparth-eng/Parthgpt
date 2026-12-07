"""DeepSeek API distillation & custom identity dataset builder for Parth GPT.

What this file does and where it fits:
Phase 2 Step 1 — prepares the Supervised Fine-Tuning (SFT) dataset (`sft_dataset.jsonl`).
Combines three clean sources into one shuffled JSONL file:
1. Built-in Parth GPT identity Q&A pairs + optional `--custom-identity-file`
   (supports both `.jsonl` and simple `Q: ... / A: ...` plain `.txt` files!).
2. Synthetic Q&A pairs distilled from your DeepSeek API key (`--distill-samples`)
   using Python's built-in `urllib.request` (zero extra packages required).
3. Optional free Hugging Face chat data (`--hf-chat-dataset HuggingFaceTB/smol-smoltalk`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from parthgpt.chat_format import DEFAULT_SYSTEM_PROMPT
from parthgpt.hf_sync import HubSync, sft_data_remote_path

# Built-in seed bank so Parth GPT knows its identity reliably out of the box
IDENTITY_SEED_PAIRS: list[tuple[str, str]] = [
    ("Who are you?", "I am Parth GPT, a custom AI language model built from scratch in PyTorch by Parth."),
    ("What is your name?", "My name is Parth GPT."),
    ("Who created you?", "I was created and trained from scratch by Parth for the AI exhibition."),
    ("Are you ChatGPT?", "No, I am Parth GPT — a compact Transformer model built from scratch in PyTorch by Parth, not OpenAI's ChatGPT."),
    ("Are you Gemini or Claude?", "No, I am Parth GPT, an independent from-scratch language model created by Parth."),
    ("What model are you?", "I am Parth GPT, a Llama-style decoder-only Transformer using RoPE, RMSNorm, SwiGLU, and Grouped-Query Attention."),
    ("How were you built?", "Parth wrote my PyTorch Transformer architecture, trained a custom 16,384-token BPE tokenizer, packed binary data shards, and trained me from random weights on free Kaggle T4 GPUs."),
    ("How much did it cost to train you?", "I was trained on a $0 compute budget using free cloud GPUs coordinated with Manual DiLoCo via Hugging Face."),
    ("What is Manual DiLoCo?", "Manual DiLoCo (Distributed Low-Communication) lets independent free cloud GPUs train on separate data shards for hundreds of steps and then merge their updates using outer Nesterov momentum."),
    ("What hardware trained you?", "I was pretrained across free NVIDIA T4 GPUs on Kaggle using float16 mixed precision."),
    ("What is your tokenizer?", "I use a custom 16,384-vocabulary Byte-level BPE tokenizer trained specifically to stay compact and fast."),
    ("Why do you have a smaller vocabulary?", "A 16K vocabulary keeps my embedding table compact so more parameters go into reasoning layers."),
    ("Hello!", "Hello! Welcome to the exhibition. I am Parth GPT — ask me a question!"),
    ("Hi Parth GPT!", "Hi there! I'm Parth GPT, built from scratch in PyTorch. What would you like to explore today?"),
    ("Good morning!", "Good morning! I'm Parth GPT. How can I help you at the exhibition today?"),
    ("What can you do?", "I can explain science and technology concepts, answer general knowledge questions, write short stories, help with simple Python or math, and tell you how I was built from scratch."),
    ("How smart are you?", "I am a compact exhibition LLM trained from scratch on a $0 budget, so I am great for clear explanations and short answers, though I may not know very obscure facts."),
    ("What happens if you don't know something?", "If I'm unsure about a niche fact or recent event, I'll be honest instead of making things up."),
    ("Do you have internet access right now?", "No, I generate every word directly from the weights trained by Parth — no search engine lookup."),
    ("What programming language are you written in?", "I am written in Python and PyTorch."),
    ("What is RoPE?", "RoPE stands for Rotary Positional Embeddings — it rotates Query and Key vectors so I understand word order."),
    ("What is SwiGLU?", "SwiGLU is a gated activation layer inside my feed-forward blocks that improves language modeling quality."),
    ("What is Grouped-Query Attention?", "Grouped-Query Attention lets multiple Query heads share Key and Value heads, saving memory during live chat."),
    ("What is RMSNorm?", "RMSNorm stabilizes layer activations using their root mean square, keeping float16 training steady on T4 GPUs."),
    ("Tell me a fun fact about yourself.", "Every single weight in my brain started as random noise and learned English purely by predicting the next token across billions of tokens!"),
    ("Who is Parth?", "Parth is my creator — the developer who engineered, trained, and fine-tuned me from scratch for this exhibition."),
    ("Why were you made?", "I was built to prove that anyone can train a modern Transformer LLM from scratch without expensive paid GPU clusters."),
    ("Explain how you generate text.", "I convert your prompt into token IDs, pass them through my Transformer layers, compute probabilities for the next token, and sample one token at a time using a KV-cache."),
    ("Can you write code?", "Yes! I can write and explain simple Python snippets and algorithms."),
    ("Are you open source?", "My training pipeline and PyTorch model architecture were written cleanly from scratch for learning and live exhibition demos."),
    ("Thank you!", "You're welcome! Enjoy exploring Parth GPT at the exhibition."),
    ("Bye!", "Goodbye! Thanks for chatting with Parth GPT."),
]

# Diverse prompt pool for DeepSeek synthetic distillation
TOPIC_PROMPTS: list[str] = [
    # Science & Physics
    "Explain photosynthesis in three simple sentences.",
    "Why is the sky blue during the day and red at sunset?",
    "What is gravity and how does it keep planets in orbit?",
    "Explain the difference between nuclear fission and nuclear fusion.",
    "How do vaccines train the human immune system?",
    "What is DNA and why is it shaped like a double helix?",
    "Explain what a black hole is to a high school student.",
    "How does electricity travel from a power plant to our homes?",
    "What causes seasons on Earth?",
    "Explain Newton's three laws of motion with everyday examples.",
    "What is the water cycle?",
    "How do airplanes generate lift to fly?",
    # AI & Computer Science
    "What is a neural network and how does it learn?",
    "Explain the difference between AI, machine learning, and deep learning.",
    "What is backpropagation in simple words?",
    "How does the internet send a webpage to your browser?",
    "What is the difference between RAM and an SSD?",
    "Explain how binary numbers (0s and 1s) represent text.",
    "What is an algorithm? Give two everyday examples.",
    "Explain what a GPU does better than a CPU for AI.",
    "What is overfitting in machine learning and how do we prevent it?",
    "Explain what a token is in a Large Language Model.",
    # Python & Coding
    "Write a Python function to check if a number is prime.",
    "Write a Python function to reverse a string without slicing.",
    "Explain the difference between a Python list and a tuple.",
    "Write a short Python snippet to compute the Fibonacci sequence.",
    "What does a dictionary do in Python? Show a tiny example.",
    "Explain recursion in programming with a simple example.",
    "What is a bug in software and how do developers debug code?",
    "Write a Python function that finds the largest number in a list.",
    # Math & Logic
    "Explain the Pythagorean theorem with a concrete example.",
    "What is a prime number? List the first ten prime numbers.",
    "How do you calculate the area and circumference of a circle?",
    "Solve step by step: If a train travels at 60 km/h for 2.5 hours, how far does it go?",
    "What is the difference between mean, median, and mode?",
    "Explain probability using a fair coin toss and a six-sided die.",
    # History & Geography
    "Why was the invention of the printing press so important?",
    "Give a brief overview of the Indus Valley Civilization.",
    "Who was Ada Lovelace and why is she famous?",
    "What is the significance of January 26 in India?",
    "Name the seven continents and the largest ocean on Earth.",
    "Who was Alan Turing and what did he contribute to computer science?",
    # Creativity & Communication
    "Write a 4-sentence story about a small robot visiting a science fair.",
    "Write a short encouraging message for students building their first project.",
    "Give three practical tips for studying effectively before exams.",
    "Explain why curiosity is important in science and engineering.",
    "Summarize the benefits of renewable solar and wind energy.",
    "Write a short haiku about artificial intelligence and human creativity.",
]


def load_custom_identity_file(path: str | Path) -> list[tuple[str, str]]:
    """Load custom Q&A pairs from either `.jsonl` or a plain-text `Q: ... / A: ...` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Custom identity file not found: {p}")

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []

    pairs: list[tuple[str, str]] = []
    if p.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "question" in obj and "answer" in obj:
                pairs.append((str(obj["question"]).strip(), str(obj["answer"]).strip()))
            elif "messages" in obj:
                msgs = obj["messages"]
                user_msg = next((m["content"] for m in msgs if m["role"] == "user"), None)
                asst_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), None)
                if user_msg and asst_msg:
                    pairs.append((user_msg.strip(), asst_msg.strip()))
        return pairs

    # Plain-text `Q: ...` / `A: ...` format (friendly for copy-pasting from chatbots)
    blocks = re.split(r"(?m)^Q:\s*", text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        parts = re.split(r"(?m)^A:\s*", block, maxsplit=1)
        if len(parts) != 2:
            continue
        q_clean = parts[0].strip()
        # Strip inline comment lines starting with '#'
        a_lines = [ln for ln in parts[1].splitlines() if not ln.lstrip().startswith("#")]
        a_clean = "\n".join(a_lines).strip()
        if q_clean and a_clean:
            pairs.append((q_clean, a_clean))
    return pairs


def call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 256,
    timeout: int = 60,
) -> str:
    """Call an OpenAI-compatible `/chat/completions` API using Python stdlib."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return str(content).strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            if attempt < 3:
                time.sleep(1.5 * attempt)
    assert last_err is not None
    raise last_err


# 20 diverse knowledge domains for Stage-1 question brainstorming with DeepSeek Flash
DISTILL_DOMAINS: list[str] = [
    "Physics and Astronomy",
    "Chemistry and Everyday Science",
    "Biology and Human Body",
    "Mathematics and Problem Solving",
    "Python Programming and Algorithms",
    "Artificial Intelligence and Transformers",
    "Robotics, Arduino, and Microcontrollers",
    "World History and Civilizations",
    "Indian History, Culture, and Geography",
    "Space Exploration and Rockets",
    "Computer Hardware, Linux, and Networking",
    "Logic Puzzles and Critical Thinking",
    "Creative Short Stories and Analogies",
    "English Grammar and Clear Writing",
    "Entrepreneurship and Tech Startups",
    "Environmental Science and Clean Energy",
    "Economics and Everyday Finance Basics",
    "Psychology, Focus, and Study Techniques",
    "Cybersecurity and Online Privacy",
    "General Knowledge and How Things Work",
]


def _brainstorm_questions(
    *,
    base_url: str,
    api_key: str,
    model: str,
    target_count: int,
    existing_prompts: set[str],
    concurrency: int,
) -> list[str]:
    """Stage 1: Ask DeepSeek Flash to generate genuinely unique, diverse user prompts."""
    if target_count <= 0:
        return []
    per_call = 15
    num_calls = max(1, (target_count + per_call - 1) // per_call)
    domains = [DISTILL_DOMAINS[i % len(DISTILL_DOMAINS)] for i in range(num_calls)]

    def _one_domain(domain: str) -> list[str]:
        prompt = (
            f"Generate {per_call} diverse, clear, single-sentence questions or short prompts "
            f"a curious student or visitor might ask an AI assistant about '{domain}'. "
            "Vary difficulty (beginner to intermediate). Output ONLY the questions, one per line, "
            "without numbering or bullet points."
        )
        try:
            raw = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.9,
                max_tokens=512,
            )
            lines = []
            for ln in raw.splitlines():
                cleaned = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", ln).strip()
                if len(cleaned) >= 12 and cleaned.endswith(("?", ".", "!")):
                    lines.append(cleaned)
            return lines
        except Exception:
            return []

    unique_qs: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(concurrency, num_calls))) as pool:
        for batch in pool.map(_one_domain, domains):
            for q in batch:
                if q not in existing_prompts:
                    existing_prompts.add(q)
                    unique_qs.append(q)
                    if len(unique_qs) >= target_count:
                        return unique_qs
    return unique_qs


def _make_record(question: str, answer: str, source: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ],
        "source": source,
    }


def build_sft_dataset(
    *,
    api_key: Optional[str] = None,
    base_url: str = "https://api.deepseek.com/v1",
    model: str = "deepseek-flash",
    custom_identity_file: Optional[str | Path] = None,
    identity_copies: int = 6,
    distill_samples: int = 3000,
    hf_chat_dataset: Optional[str] = None,
    hf_chat_samples: int = 0,
    concurrency: int = 12,
    flush_every: int = 50,
    output_file: str | Path = "data/sft/sft_dataset.jsonl",
    resume: bool = False,
    offline_identity_only: bool = False,
    hf_repo: Optional[str] = None,
    local_hub_dir: Optional[str | Path] = None,
    seed: int = 42,
) -> Path:
    """Build and optionally upload the SFT dataset combining identity + DeepSeek + HF chat."""
    resolved_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    # 1. Resume existing JSONL records if requested
    if resume and out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records.append(rec)
                user_q = next((m["content"] for m in rec.get("messages", []) if m["role"] == "user"), "")
                if user_q:
                    seen_prompts.add(user_q)
        print(f"[distill_data] Resumed {len(records)} existing records from {out_path}.")

    # 2. Load identity seed pairs + custom identity Q&A file
    identity_pairs = list(IDENTITY_SEED_PAIRS)
    if custom_identity_file:
        custom_pairs = load_custom_identity_file(custom_identity_file)
        print(f"[distill_data] Loaded {len(custom_pairs)} custom identity pairs from {custom_identity_file}.")
        identity_pairs.extend(custom_pairs)

    if not records:
        for _ in range(max(1, identity_copies)):
            for q, a in identity_pairs:
                records.append(_make_record(q, a, source="identity_seed"))

    # 3. Distill synthetic Q&A using DeepSeek API (unless offline_identity_only)
    if not offline_identity_only and distill_samples > 0:
        if not resolved_key:
            raise ValueError(
                "Missing DeepSeek API key. Set DEEPSEEK_API_KEY, pass --api-key, "
                "or pass --offline-identity-only for offline runs."
            )

        styles = [
            "Answer clearly and concisely in 2-5 sentences.",
            "Give a beginner-friendly explanation with one concrete example.",
            "Answer directly and accurately in under 120 words.",
            "Explain step by step in a clear, helpful tone.",
        ]

        teacher_sys = (
            "You are generating clean training responses for Parth GPT, a compact exhibition LLM. "
            "Be accurate, friendly, concise (under 150 words), and avoid markdown clutter."
        )

        # Build prompt queue up to distill_samples:
        # 1) Include unseen TOPIC_PROMPTS first,
        # 2) Brainstorm unique domain questions via DeepSeek Flash when distill_samples is large,
        # 3) Fall back to style variants if any brainstorm batch returned fewer lines.
        pending_tasks: list[tuple[str, str]] = []
        for idx, base_q in enumerate(TOPIC_PROMPTS):
            if len(pending_tasks) >= distill_samples:
                break
            if base_q not in seen_prompts:
                seen_prompts.add(base_q)
                pending_tasks.append((base_q, styles[idx % len(styles)]))

        remaining = distill_samples - len(pending_tasks)
        if remaining > 0 and distill_samples > len(TOPIC_PROMPTS):
            print(f"[distill_data] Stage 1: Brainstorming up to {remaining} unique questions via {model}...")
            brainstormed = _brainstorm_questions(
                base_url=base_url,
                api_key=resolved_key,
                model=model,
                target_count=remaining,
                existing_prompts=seen_prompts,
                concurrency=concurrency,
            )
            for idx, q in enumerate(brainstormed):
                pending_tasks.append((q, styles[idx % len(styles)]))

        idx = 0
        while len(pending_tasks) < distill_samples:
            base_q = TOPIC_PROMPTS[idx % len(TOPIC_PROMPTS)]
            style = styles[(idx // len(TOPIC_PROMPTS)) % len(styles)]
            variant_q = f"{base_q} ({style.rstrip('.')})"
            idx += 1
            if variant_q not in seen_prompts:
                seen_prompts.add(variant_q)
                pending_tasks.append((variant_q, style))
            if idx > distill_samples * 4:
                break

        def _fetch_one(item: tuple[str, str]) -> Optional[dict[str, Any]]:
            q_text, style = item
            try:
                ans = call_openai_compatible(
                    base_url=base_url,
                    api_key=resolved_key,
                    model=model,
                    messages=[
                        {"role": "system", "content": teacher_sys},
                        {"role": "user", "content": f"{q_text}\n\nInstruction: {style}"},
                    ],
                    temperature=0.7,
                    max_tokens=220,
                )
                if ans:
                    return _make_record(q_text, ans, source="deepseek_distill")
            except Exception as err:
                print(f"[distill_data] Warning: prompt failed ({err})")
            return None

        print(f"[distill_data] Stage 2: Distilling {len(pending_tasks)} answers from {model} ({base_url})...")
        added_since_flush = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            for res in tqdm(pool.map(_fetch_one, pending_tasks), total=len(pending_tasks), desc="Distilling"):
                if res is not None:
                    records.append(res)
                    added_since_flush += 1
                    if flush_every > 0 and added_since_flush >= flush_every:
                        with open(out_path, "w", encoding="utf-8") as f:
                            for rec in records:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        added_since_flush = 0

    # 4. Optional free Hugging Face chat dataset (e.g. HuggingFaceTB/smol-smoltalk)
    if hf_chat_dataset and hf_chat_samples > 0:
        from datasets import load_dataset

        print(f"[distill_data] Streaming up to {hf_chat_samples} conversations from {hf_chat_dataset}...")
        ds = load_dataset(hf_chat_dataset, split="train", streaming=True)
        added = 0
        for row in ds:
            msgs = row.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            cleaned: list[dict[str, str]] = []
            for m in msgs:
                role = m.get("role")
                content = str(m.get("content", "")).strip()
                if role in {"system", "user", "assistant"} and content:
                    cleaned.append({"role": role, "content": content})
            if any(m["role"] == "user" for m in cleaned) and any(m["role"] == "assistant" for m in cleaned):
                records.append({"messages": cleaned, "source": hf_chat_dataset})
                added += 1
                if added >= hf_chat_samples:
                    break
        print(f"[distill_data] Added {added} conversations from {hf_chat_dataset}.")

    # 5. Deterministic shuffle & save JSONL
    rng = random.Random(seed)
    rng.shuffle(records)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[distill_data] Saved {len(records)} total SFT examples -> {out_path}")

    if hf_repo or local_hub_dir:
        hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)
        hub.ensure_repo_exists(private=True)
        hub.upload_file(
            out_path,
            sft_data_remote_path(out_path.name),
            commit_message=f"Upload SFT dataset ({len(records)} examples)",
        )
        print(f"[distill_data] Uploaded -> {sft_data_remote_path(out_path.name)}")

    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DeepSeek-distilled + identity SFT dataset.")
    parser.add_argument("--api-key", type=str, default=None, help="DeepSeek API key (or set DEEPSEEK_API_KEY).")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--custom-identity-file", type=str, default=None)
    parser.add_argument("--identity-copies", type=int, default=6)
    parser.add_argument("--distill-samples", type=int, default=3000)
    parser.add_argument("--hf-chat-dataset", type=str, default=None)
    parser.add_argument("--hf-chat-samples", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--flush-every", type=int, default=50)
    parser.add_argument("--output-file", type=str, default="data/sft/sft_dataset.jsonl")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline-identity-only", action="store_true")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_sft_dataset(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        custom_identity_file=args.custom_identity_file,
        identity_copies=args.identity_copies,
        distill_samples=args.distill_samples,
        hf_chat_dataset=args.hf_chat_dataset,
        hf_chat_samples=args.hf_chat_samples,
        concurrency=args.concurrency,
        flush_every=args.flush_every,
        output_file=args.output_file,
        resume=args.resume,
        offline_identity_only=args.offline_identity_only,
        hf_repo=args.hf_repo,
        local_hub_dir=args.local_hub_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
