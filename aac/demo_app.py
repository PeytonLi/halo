"""Live demo endpoint for the showcase site: the 4-bit GGUF on llama-server behind one POST route.

    modal deploy aac/demo_app.py

POST /expand {"context": [["Them", "How was school?"]], "typed": "i w g", "replies": 5}
  -> {"guesses": ["It was great", ...], "replies": 5, "seconds": 2.4}
Decoding is the eval's: one greedy reply plus replies-1 sampled at temperature 1.0, merged by task.combine. One L4
at most, idle after 10 minutes, so a public URL cannot run up a bill.
"""

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

AAC_DIR = Path(__file__).parent
GGUF = "/mnt/halo/aac/runs/sft6/gguf/model-Q4_K_M.gguf"
SERVER = "http://localhost:8080"
MAX_TURNS, MAX_TURN_CHARS, MAX_ITEMS = 6, 300, 25
ITEM = re.compile(r"^[a-z][a-z']{0,19}$")

app = modal.App("aac-expander-demo")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install("fastapi[standard]")
    .add_local_dir(AAC_DIR, "/root/aac", ignore=["__pycache__", "data"])
)


def _post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(f"{SERVER}{path}", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def _chat(messages: list[dict], temperature: float, n: int) -> list[str]:
    payload = {"messages": messages, "temperature": temperature, "n": n, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
    return [c["message"].get("content") or "" for c in _post("/v1/chat/completions", payload)["choices"]]


@app.cls(image=image, gpu="L4", volumes={"/mnt/halo": volume}, scaledown_window=600, max_containers=1, timeout=300)
@modal.concurrent(max_inputs=8)
class Demo:
    @modal.enter()
    def start(self) -> None:
        sys.path.insert(0, "/root/aac")
        self.server = subprocess.Popen(
            ["/app/llama-server", "-m", GGUF, "--port", "8080", "-ngl", "999", "--jinja",
             "--parallel", "16", "--ctx-size", str(16 * 2048), "--kv-unified", "-fa", "on"],
        )  # fmt: skip
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.server.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.server.returncode}")
            try:
                if urllib.request.urlopen(f"{SERVER}/health", timeout=5).status == 200:
                    return
            except OSError:
                time.sleep(2)
        raise TimeoutError("llama-server not healthy after 10 min")

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException  # noqa: PLC0415  (only in the image)
        from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
        from task import build_messages, combine  # noqa: PLC0415  (on sys.path once the container starts)

        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

        @api.get("/health")
        def health() -> dict:
            return {"ok": True}

        @api.post("/expand")
        def expand(body: dict) -> dict:
            typed = str(body.get("typed", "")).lower().split()
            context = body.get("context") or []
            replies = int(body.get("replies", 5))
            if not 1 <= len(typed) <= MAX_ITEMS or not all(ITEM.match(t) for t in typed):
                raise HTTPException(422, f"typed: 1 to {MAX_ITEMS} space-separated letters or words")
            if not 1 <= replies <= 17:
                raise HTTPException(422, "replies: 1 to 17")
            if not isinstance(context, list) or len(context) > MAX_TURNS or not all(
                isinstance(t, list) and len(t) == 2 and t[0] in ("You", "Them") and isinstance(t[1], str)
                and len(t[1]) <= MAX_TURN_CHARS for t in context
            ):  # fmt: skip
                raise HTTPException(422, f'context: up to {MAX_TURNS} ["You" or "Them", text] pairs')
            start = time.time()
            messages = build_messages(context, typed)
            outputs = _chat(messages, 0.0, 1) + (_chat(messages, 1.0, replies - 1) if replies > 1 else [])
            guesses = combine(outputs, typed).splitlines()
            return {"guesses": [g.split(". ", 1)[-1] for g in guesses], "replies": replies,
                    "seconds": round(time.time() - start, 2)}  # fmt: skip

        return api
