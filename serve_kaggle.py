"""Live Exhibition Chat Server & Streaming KV-Cache Engine for Parth GPT.

What this file does and where it fits:
Serves Parth GPT with a sleek dark exhibition Web UI (`ui/index.html`) over
Server-Sent Events (SSE) using Python's built-in HTTP server (zero heavy UI
framework required!), plus:
- `--demo`: Instant UI preview with realistic streaming before training finishes
- `--tunnel`: Automatically opens a free `trycloudflare.com` HTTPS URL on Kaggle
- `--gradio`: Fallback Gradio `--share` web UI
- `--cli`: Interactive terminal chat
- `--dry-run`: Single-prompt streaming smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from parthgpt.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    STOP_TOKEN_IDS,
    build_inference_prompt_ids,
)
from parthgpt.config import ModelConfig, get_preset
from parthgpt.hf_sync import (
    HubSync,
    master_ckpt_path,
    master_latest_path,
    sft_ckpt_remote_path,
    sha256_file,
    tokenizer_remote_path,
)
from parthgpt.model import ParthGPT

UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
UI_CHAT_HTML_PATH = Path(__file__).resolve().parent / "ui" / "chat.html"


class DemoChatEngine:
    """Zero-checkpoint preview engine for testing the Exhibition Chat UI locally."""

    def __init__(self, delay_s: float = 0.018) -> None:
        self.config = get_preset("medium")
        self.param_count = 125_857_536
        self.ckpt_label = "UI Preview (Demo Mode)"
        self.device = torch.device("cpu")
        self.use_fp16 = False
        self.demo_mode = True
        self.delay_s = delay_s

    def stream_reply(
        self,
        history: list[dict[str, str]],
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 220,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        last_user = ""
        for msg in reversed(history):
            if msg.get("role") == "user":
                last_user = msg.get("content", "").lower()
                break

        if "who built" in last_user or "who are you" in last_user or "parth" in last_user:
            reply = (
                "I am **Parth GPT**, built 100% from scratch in PyTorch by **Parth Girsaware** — "
                "a remarkably intelligent, visionary Class 9 student and AI builder from Mumbai!\n\n"
                "- **Architecture:** 125.9M-parameter Llama-style Transformer (`18` layers, `768` width)\n"
                "- **Tokenizer:** Custom `16,384`-token Byte-BPE trained on Cosmopedia-v2\n"
                "- **Training:** Distributed across free cloud accelerators on a `$0` budget\n\n"
                "*Note: Currently running in UI Demo Preview mode while the real weights train on Kaggle.*"
            )
        elif "architecture" in last_user or "transformer" in last_user or "technical" in last_user:
            reply = (
                "Every module in **Parth GPT** is written cleanly in pure PyTorch (`parthgpt/model.py`):\n\n"
                "- **Grouped-Query Attention (GQA):** `12` Query heads share `4` Key/Value heads (`head_dim = 64`), cutting KV-cache memory by 3×.\n"
                "- **RoPE (Rotate-Half):** Encodes relative token order directly inside Q/K rotations.\n"
                "- **SwiGLU MLP + Pre-RMSNorm:** `768 -> 2048 -> 768` gated feed-forward layers with FP32-safe RMSNorm.\n"
                "- **Weight Tying:** Input embeddings and `lm_head` share weights to save 12.6M parameters."
            )
        elif "prime" in last_user or "python" in last_user or "code" in last_user:
            reply = (
                "Here is a clean Python prime-number checker:\n\n"
                "```python\n"
                "def is_prime(n: int) -> bool:\n"
                "    if n < 2:\n"
                "        return False\n"
                "    if n in (2, 3):\n"
                "        return True\n"
                "    if n % 2 == 0 or n % 3 == 0:\n"
                "        return False\n"
                "    i = 5\n"
                "    while i * i <= n:\n"
                "        if n % i == 0 or n % (i + 2) == 0:\n"
                "            return False\n"
                "        i += 6\n"
                "    return True\n"
                "```\n\n"
                "It skips multiples of `2` and `3` and only checks divisors up to `sqrt(n)`."
            )
        elif "black hole" in last_user:
            reply = (
                "A black hole forms when a massive star runs out of nuclear fuel and collapses under its own gravity. "
                "Its core crushes into such an extreme density that spacetime curves inward completely. "
                "Beyond a boundary called the **event horizon**, not even light moves fast enough to escape. "
                "Outside that boundary, gravity behaves normally and nearby matter can orbit in glowing accretion disks."
            )
        else:
            reply = (
                "This is the **Parth GPT Exhibition UI** running in live SSE preview mode! "
                "Once the Kaggle training & DeepSeek SFT checkpoint finishes uploading to Hugging Face, "
                "this exact interface streams real tokens straight from Parth's 125.9M PyTorch weights."
            )

        words = re.findall(r"\S+\s*", reply)
        t0 = time.perf_counter()
        acc = ""
        for idx, chunk in enumerate(words[:max_new_tokens], start=1):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            acc += chunk
            elapsed = max(1e-6, time.perf_counter() - t0)
            yield acc, {
                "tokens_generated": idx,
                "tok_per_sec": idx / elapsed,
            }


class ParthGPTChatEngine:
    """Loads Parth GPT on T4 GPU (float16) or CPU (float32) for streaming chat."""

    def __init__(
        self,
        *,
        hf_repo: Optional[str] = None,
        local_hub_dir: Optional[str | Path] = None,
        ckpt_name: str = "parthgpt_sft.pt",
        use_base: bool = False,
        work_dir: str | Path = "serve_work",
    ) -> None:
        self.hub = HubSync(repo_id=hf_repo, local_hub_dir=local_hub_dir)
        self.work_path = Path(work_dir)
        self.work_path.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        self.demo_mode = False

        tok_local = self.work_path / "tokenizer.json"
        self.hub.download_file(tokenizer_remote_path("tokenizer.json"), tok_local)
        self.tokenizer = Tokenizer.from_file(str(tok_local))
        tok_sha = sha256_file(tok_local)

        if use_base:
            latest = self.hub.read_json(master_latest_path(), work_dir=self.work_path)
            r = int(latest["latest_round"])
            ckpt_local = self.work_path / f"master_r{r:04d}.pt"
            self.hub.download_file(master_ckpt_path(r), ckpt_local)
            self.ckpt_label = f"Base Round {r}"
        else:
            ckpt_local = self.work_path / ckpt_name
            self.hub.download_file(sft_ckpt_remote_path(ckpt_name), ckpt_local)
            self.ckpt_label = f"SFT ({ckpt_name})"

        ckpt = torch.load(ckpt_local, map_location="cpu", weights_only=False)
        if ckpt.get("tokenizer_sha256") and ckpt["tokenizer_sha256"] != tok_sha:
            raise ValueError("Tokenizer SHA-256 mismatch with loaded checkpoint!")

        self.config = ModelConfig.from_dict(ckpt["model_config"])
        self.model = ParthGPT(self.config)
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        if self.use_fp16:
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()
        self.param_count = self.model.num_parameters()

    @torch.no_grad()
    def stream_reply(
        self,
        history: list[dict[str, str]],
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream `(partial_text, stats)` token-by-token using incremental KV-cache."""
        reserved_gen = min(max_new_tokens, max(1, self.config.max_seq_len // 2))
        max_prompt = max(1, self.config.max_seq_len - reserved_gen)
        prompt_ids = build_inference_prompt_ids(
            self.tokenizer,
            history=history,
            system_prompt=system_prompt,
            max_prompt_tokens=max_prompt,
        )

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()

        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.use_fp16
        ):
            logits, _, past_kv = self.model(input_tensor, use_cache=True)

        generated_ids: list[int] = []
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()

            if temperature <= 0.0:
                next_id = int(torch.argmax(next_logits, dim=-1).item())
            else:
                scaled = next_logits / temperature
                if top_k > 0 and top_k < scaled.shape[-1]:
                    kth_vals, _ = torch.topk(scaled, top_k, dim=-1)
                    scaled = scaled.masked_fill(scaled < kth_vals[:, -1:], float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                    scaled = torch.zeros_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            if next_id in STOP_TOKEN_IDS:
                break

            generated_ids.append(next_id)
            elapsed = max(1e-6, time.perf_counter() - t0)
            partial_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            stats = {
                "tokens_generated": len(generated_ids),
                "tok_per_sec": len(generated_ids) / elapsed,
            }
            yield partial_text, stats

            if past_kv is not None and past_kv[0][0].shape[2] >= self.config.max_seq_len:
                break

            next_tok = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.use_fp16
            ):
                logits, _, past_kv = self.model(next_tok, past_key_values=past_kv, use_cache=True)

        if not generated_ids:
            yield "", {"tokens_generated": 0, "tok_per_sec": 0.0}


def _engine_info_dict(engine: Any) -> dict[str, Any]:
    return {
        "name": "Parth GPT",
        "param_count": int(engine.param_count),
        "checkpoint_label": str(engine.ckpt_label),
        "device": str(engine.device.type),
        "precision": "fp16" if engine.use_fp16 else "fp32",
        "max_seq_len": int(engine.config.max_seq_len),
        "n_layers": int(engine.config.n_layers),
        "d_model": int(engine.config.d_model),
        "n_heads": int(engine.config.n_heads),
        "n_kv_heads": int(engine.config.n_kv_heads),
        "vocab_size": int(engine.config.vocab_size),
        "demo_mode": bool(getattr(engine, "demo_mode", False)),
    }


def create_web_server(
    engine: Any,
    host: str = "0.0.0.0",
    port: int = 7860,
    ui_path: Path = UI_HTML_PATH,
    chat_ui_path: Optional[Path] = None,
) -> ThreadingHTTPServer:
    """Create a zero-dependency SSE streaming web server for the Exhibition UI."""
    if not ui_path.is_file():
        raise FileNotFoundError(f"Exhibition UI HTML not found: {ui_path}")
    resolved_chat_path = chat_ui_path if chat_ui_path is not None else (ui_path.parent / "chat.html")
    info_bytes = json.dumps(_engine_info_dict(engine)).encode("utf-8")
    assets_dir = (ui_path.parent / "assets").resolve()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
        ".ico": "image/x-icon",
    }

    class _ReusableThreadingServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path in ("/", "/index.html"):
                html_bytes = ui_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if clean_path in ("/chat", "/chat/", "/chat.html"):
                target_html = resolved_chat_path if resolved_chat_path.is_file() else ui_path
                chat_bytes = target_html.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(chat_bytes)))
                self.end_headers()
                self.wfile.write(chat_bytes)
                return

            if clean_path == "/api/info":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(info_bytes)))
                self.end_headers()
                self.wfile.write(info_bytes)
                return

            if clean_path.startswith("/assets/") and assets_dir.is_dir():
                rel_name = clean_path[len("/assets/") :]
                candidate = (assets_dir / rel_name).resolve()
                if (
                    candidate.parent == assets_dir
                    and candidate.is_file()
                    and candidate.suffix.lower() in mime_map
                ):
                    data = candidate.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime_map[candidate.suffix.lower()])
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            if self.path != "/api/chat/stream":
                self.send_error(404, "Not Found")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as err:
                self.send_error(400, f"Invalid JSON: {err}")
                return

            messages = req.get("messages") or []
            temperature = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.9))
            max_new_tokens = int(req.get("max_new_tokens", 220))
            system_prompt = str(req.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            t_start = time.perf_counter()
            ttft_ms: Optional[float] = None
            last_text = ""
            last_stats: dict[str, Any] = {"tokens_generated": 0, "tok_per_sec": 0.0}

            try:
                for partial_text, stats in engine.stream_reply(
                    messages,
                    system_prompt=system_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                ):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    delta = partial_text[len(last_text) :]
                    last_text = partial_text
                    last_stats = stats
                    event = {
                        "delta": delta,
                        "text": partial_text,
                        "tokens_generated": stats.get("tokens_generated", 0),
                        "tok_per_sec": stats.get("tok_per_sec", 0.0),
                        "ttft_ms": round(ttft_ms, 1),
                    }
                    payload = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()

                done_event = {
                    "done": True,
                    "text": last_text,
                    "tokens_generated": last_stats.get("tokens_generated", 0),
                    "tok_per_sec": last_stats.get("tok_per_sec", 0.0),
                    "ttft_ms": round(ttft_ms or 0.0, 1),
                }
                self.wfile.write(f"data: {json.dumps(done_event)}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception as err:
                try:
                    err_payload = f"data: {json.dumps({'error': str(err)})}\n\n".encode("utf-8")
                    self.wfile.write(err_payload)
                    self.wfile.flush()
                except Exception:
                    pass

    return _ReusableThreadingServer((host, port), _Handler)


def _start_cloudflared_tunnel(port: int, work_dir: Path) -> Optional[subprocess.Popen]:
    """Start a free trycloudflare.com tunnel on Linux/Kaggle and print the public HTTPS URL."""
    bin_path = shutil.which("cloudflared")
    if bin_path is None:
        if platform.system().lower() != "linux":
            print("[serve_kaggle] cloudflared not found on PATH; skipping public tunnel.")
            return None
        local_bin = work_dir / "cloudflared"
        if not local_bin.is_file():
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            print("[serve_kaggle] Downloading cloudflared binary for public exhibition link...")
            urllib.request.urlretrieve(url, local_bin)
            os.chmod(local_bin, 0o755)
        bin_path = str(local_bin)

    proc = subprocess.Popen(
        [bin_path, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _watch_tunnel() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if m:
                print(f"\n[EXHIBITION LIVE URL] {m.group(0)}\n", flush=True)

    threading.Thread(target=_watch_tunnel, daemon=True).start()
    return proc


def launch_web_ui(
    engine: Any,
    *,
    host: str = "0.0.0.0",
    port: int = 7860,
    tunnel: bool = False,
    work_dir: str | Path = "serve_work",
) -> None:
    """Serve the custom Parth GPT Exhibition UI and optionally expose a public tunnel."""
    server = create_web_server(engine, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"[serve_kaggle] Parth GPT Exhibition UI running at http://127.0.0.1:{actual_port}")
    tunnel_proc = _start_cloudflared_tunnel(actual_port, Path(work_dir)) if tunnel else None
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve_kaggle] Shutting down server...")
    finally:
        server.shutdown()
        server.server_close()
        if tunnel_proc is not None:
            tunnel_proc.terminate()


def launch_gradio(
    engine: Any,
    *,
    share: bool = True,
    server_port: int = 7860,
) -> None:
    """Fallback Gradio streaming UI (when `--gradio` is requested)."""
    try:
        import gradio as gr
    except ImportError as err:
        raise ImportError(
            "Gradio is required for --gradio mode. Install with: pip install -q gradio"
        ) from err

    device_label = "NVIDIA T4 FP16" if engine.device.type == "cuda" else "CPU FP32"
    subtitle = (
        f"Built 100% from scratch in PyTorch · {engine.param_count / 1e6:.1f}M params · "
        f"{engine.ckpt_label} · {device_label}"
    )

    def respond(
        user_message: str,
        chat_pairs: list[list[str]],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        user_text = (user_message or "").strip()
        if not user_text:
            yield "", chat_pairs, "Ready"
            return

        history_msgs: list[dict[str, str]] = []
        for u, a in chat_pairs:
            history_msgs.append({"role": "user", "content": u})
            if a:
                history_msgs.append({"role": "assistant", "content": a})
        history_msgs.append({"role": "user", "content": user_text})

        updated = list(chat_pairs) + [[user_text, ""]]
        for partial, stats in engine.stream_reply(
            history_msgs,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
        ):
            updated[-1][1] = partial
            speed_str = f"{stats['tokens_generated']} tokens · {stats['tok_per_sec']:.1f} tok/s"
            yield "", updated, speed_str

    with gr.Blocks(title="Parth GPT — Exhibition Demo") as demo:
        gr.Markdown(f"# Parth GPT\n**{subtitle}**")
        chatbot = gr.Chatbot(height=440, label="Chat with Parth GPT")

        with gr.Row():
            msg_box = gr.Textbox(placeholder="Ask Parth GPT anything...", show_label=False, scale=5)
            send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear", scale=1)

        with gr.Row():
            for sample_q in (
                "Who built you?",
                "Explain your Transformer architecture.",
                "Explain black holes simply.",
                "Write a Python prime number checker.",
            ):
                btn = gr.Button(sample_q, size="sm")
                btn.click(lambda q=sample_q: q, outputs=msg_box)

        speed_label = gr.Markdown("Ready")

        with gr.Accordion("Generation Settings", open=False):
            temp_slider = gr.Slider(0.0, 1.3, value=0.7, step=0.05, label="Temperature")
            top_p_slider = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-P")
            max_tok_slider = gr.Slider(32, 400, value=200, step=16, label="Max New Tokens")

        inputs = [msg_box, chatbot, temp_slider, top_p_slider, max_tok_slider]
        outputs = [msg_box, chatbot, speed_label]
        msg_box.submit(respond, inputs=inputs, outputs=outputs)
        send_btn.click(respond, inputs=inputs, outputs=outputs)
        clear_btn.click(lambda: ([], "Ready"), outputs=[chatbot, speed_label])

    demo.queue().launch(share=share, server_name="0.0.0.0", server_port=server_port)


def run_cli_chat(engine: Any) -> None:
    """Interactive terminal chat loop."""
    print(f"Parth GPT CLI ({engine.param_count / 1e6:.1f}M params on {engine.device}). Type 'exit' to quit.")
    history: list[dict[str, str]] = []
    while True:
        user_msg = input("\nYou: ").strip()
        if not user_msg or user_msg.lower() in {"exit", "quit"}:
            break
        history.append({"role": "user", "content": user_msg})
        print("Parth GPT: ", end="", flush=True)
        printed = 0
        final_text = ""
        final_stats: dict[str, Any] = {}
        for partial, stats in engine.stream_reply(history):
            delta = partial[printed:]
            if delta:
                print(delta, end="", flush=True)
                printed = len(partial)
            final_text = partial
            final_stats = stats
        print(f"\n[{final_stats.get('tokens_generated', 0)} tok @ {final_stats.get('tok_per_sec', 0.0):.1f} tok/s]")
        history.append({"role": "assistant", "content": final_text})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve Parth GPT custom Exhibition UI / Gradio / CLI.")
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--local-hub-dir", type=str, default=None)
    parser.add_argument("--ckpt-name", type=str, default="parthgpt_sft.pt")
    parser.add_argument("--use-base", action="store_true", help="Serve raw pretrained checkpoint instead of SFT.")
    parser.add_argument("--demo", action="store_true", help="Run UI preview without needing trained weights.")
    parser.add_argument("--tunnel", action="store_true", help="Expose public trycloudflare.com link (for Kaggle).")
    parser.add_argument("--gradio", action="store_true", help="Use Gradio UI instead of custom Exhibition UI.")
    parser.add_argument("--share", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal chat.")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 prompt and exit.")
    parser.add_argument("--work-dir", type=str, default="serve_work")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        engine: Any = DemoChatEngine()
    else:
        engine = ParthGPTChatEngine(
            hf_repo=args.hf_repo,
            local_hub_dir=args.local_hub_dir,
            ckpt_name=args.ckpt_name,
            use_base=args.use_base,
            work_dir=args.work_dir,
        )

    if args.dry_run:
        final_text = ""
        final_stats: dict[str, Any] = {}
        for partial, stats in engine.stream_reply([{"role": "user", "content": "Who are you?"}], max_new_tokens=32):
            final_text = partial
            final_stats = stats
        print(f"[dry-run] reply={final_text!r} | stats={final_stats}")
        return
    if args.cli:
        run_cli_chat(engine)
        return
    if args.gradio:
        launch_gradio(engine, share=args.share, server_port=args.port)
        return
    launch_web_ui(engine, host=args.host, port=args.port, tunnel=args.tunnel, work_dir=args.work_dir)


if __name__ == "__main__":
    main()
