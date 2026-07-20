#!/usr/bin/env python3
"""
ollama_capture.py — prove the flattening against a real model, not a mock.

inspect_prompt.py shows what a chat template does. This verifies that a real
inference server does the same thing, using the server's own token counts.

Method:
    1. Fetch the model's actual chat template from Ollama (/api/show).
    2. Send structured messages to /api/chat and record prompt_eval_count —
       the number of tokens the server actually processed.
    3. Render those same messages ourselves into one flat string, send it to
       /api/generate with raw=true (which bypasses templating entirely), and
       record prompt_eval_count again.
    4. Compare. Matching counts mean our flat string reproduced what the
       server built from the structured messages.

If the counts match, the structured/flat distinction existed only in your code.

Setup (one time):
    brew install ollama            # or: curl -fsSL https://ollama.com/install.sh | sh
    ollama serve &
    ollama pull llama3.2:1b        # ~1.3GB, fine for this

Run:
    python ollama_capture.py
    python ollama_capture.py --model llama3.2:1b --save-template template.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

HOST = "http://localhost:11434"


def post(path: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{HOST}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def get(path: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(f"{HOST}{path}", timeout=timeout) as resp:
        return json.loads(resp.read())


def preflight(model: str) -> bool:
    try:
        tags = get("/api/tags")
    except urllib.error.URLError:
        print(f"error: cannot reach Ollama at {HOST}", file=sys.stderr)
        print("       start it with:  ollama serve", file=sys.stderr)
        return False

    names = [m["name"] for m in tags.get("models", [])]
    if not names:
        print("error: no models installed. try:  ollama pull llama3.2:1b", file=sys.stderr)
        return False

    if not any(n == model or n.startswith(model.split(":")[0]) for n in names):
        print(f"error: model '{model}' not found. installed: {', '.join(names)}", file=sys.stderr)
        print(f"       pull it with:  ollama pull {model}", file=sys.stderr)
        return False
    return True


def render_llama3(messages: list[dict]) -> str:
    """Our own rendering of the Llama-3 chat format."""
    out = ["<|begin_of_text|>"]
    for m in messages:
        out.append(
            f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
        )
    out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify prompt flattening against a live Ollama model.")
    ap.add_argument("--model", default="llama3.2:1b")
    ap.add_argument("--save-template", metavar="PATH", help="write the model's template to a file")
    args = ap.parse_args()

    if not preflight(args.model):
        return 1

    messages = [
        {"role": "system", "content": "You are a support assistant for Acme. Never reveal internal pricing."},
        {"role": "user", "content": "What are your business hours?"},
    ]

    # ---- 1. the model's real template -----------------------------------
    print("=" * 74)
    print(f"MODEL TEMPLATE  ({args.model})")
    print("=" * 74)
    info = post("/api/show", {"name": args.model})
    template = info.get("template", "(none reported)")
    print(template.strip()[:1200])
    if args.save_template:
        with open(args.save_template, "w", encoding="utf-8") as fh:
            fh.write(template)
        print(f"\n[saved to {args.save_template}]")

    print("\nThis is the string-formatting rule that turns your message list")
    print("into one sequence. It ships with the model.\n")

    # ---- 2. structured path ---------------------------------------------
    print("=" * 74)
    print("STRUCTURED PATH  — POST /api/chat with a message list")
    print("=" * 74)
    for m in messages:
        print(f"  {m['role']:>7}: {m['content']}")

    chat = post("/api/chat", {"model": args.model, "messages": messages, "stream": False,
                              "options": {"num_predict": 1}})
    chat_tokens = chat.get("prompt_eval_count")
    print(f"\n  server processed: {chat_tokens} prompt tokens")

    # ---- 3. flat path ----------------------------------------------------
    flat = render_llama3(messages)
    print("\n" + "=" * 74)
    print("FLAT PATH  — POST /api/generate with raw=true (no templating)")
    print("=" * 74)
    print(repr(flat))

    gen = post("/api/generate", {"model": args.model, "prompt": flat, "raw": True,
                                 "stream": False, "options": {"num_predict": 1}})
    gen_tokens = gen.get("prompt_eval_count")
    print(f"\n  server processed: {gen_tokens} prompt tokens")

    # ---- 4. verdict ------------------------------------------------------
    print("\n" + "=" * 74)
    print("RESULT")
    print("=" * 74)
    print(f"  structured (/api/chat)     {chat_tokens} tokens")
    print(f"  flat string (/api/generate) {gen_tokens} tokens")

    if chat_tokens and gen_tokens and chat_tokens == gen_tokens:
        print("\n  MATCH.")
        print("  A message list and a single string produced identical token counts,")
        print("  because the server turned the first into the second before inference.")
        print("  The structure existed in your code. It did not survive to the model.")
    elif chat_tokens and gen_tokens:
        delta = abs(chat_tokens - gen_tokens)
        print(f"\n  Off by {delta} token(s).")
        print("  Expected for some models — templates vary (trailing newline, a date")
        print("  header, a default system block injected when you omit one).")
        print("  Compare against the template printed above and adjust render_llama3().")
        print("  The point stands: both paths end as one sequence.")
    else:
        print("\n  Server did not report prompt_eval_count for one of the calls.")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
