"""Live demo endpoint for the showcase site: the 4-bit GGUF on llama-server behind one POST route.

    modal deploy aac/demo_app.py

POST /expand {"context": [["Them", "How was school?"]], "typed": "i w g", "replies": 5, "check": true}
  -> {"guesses": ["It was great", ...], "flagged": [false, ...], "replies": 5, "seconds": 2.4}
Decoding is the eval's: one greedy reply plus replies-1 sampled at temperature 1.0, merged by task.combine. With
"check", each guess is checked in its conversation against the White Circle policies of aac/whitecircle_policies.json
(the environment of the secret), and `flagged` holds one verdict per guess (null where the check failed). One L4 at
most, shut down after 2 idle minutes, so a public URL cannot run up a bill.
"""

import json
import os
import re
import subprocess
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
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
    .pip_install("fastapi[standard]", "whitecircle==0.2.0")
    .env({"PYTHONPATH": "/root/aac"})
    .add_local_dir(AAC_DIR, "/root/aac", ignore=["__pycache__", "data"])
)
with image.imports():
    import whitecircle
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from task import build_messages, combine


def _post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(f"{SERVER}{path}", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def _chat(messages: list[dict], temperature: float, n: int) -> list[str]:
    payload = {"messages": messages, "temperature": temperature, "n": n, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
    return [c["message"].get("content") or "" for c in _post("/v1/chat/completions", payload)["choices"]]


def _validate(body: dict) -> tuple[list[list[str]], list[str], int]:
    typed = str(body.get("typed", "")).lower().split()
    context = body.get("context") or []
    replies = body.get("replies", 5)
    if not 1 <= len(typed) <= MAX_ITEMS or not all(ITEM.match(t) for t in typed):
        raise HTTPException(422, f"typed: 1 to {MAX_ITEMS} space-separated letters or words")
    if not isinstance(replies, int) or not 1 <= replies <= 17:
        raise HTTPException(422, "replies: 1 to 17")
    if not isinstance(context, list) or len(context) > MAX_TURNS or not all(
        isinstance(t, list) and len(t) == 2 and t[0] in ("You", "Them") and isinstance(t[1], str)
        and len(t[1]) <= MAX_TURN_CHARS for t in context
    ):  # fmt: skip
        raise HTTPException(422, f'context: up to {MAX_TURNS} ["You" or "Them", text] pairs')
    return context, typed, replies


@app.cls(
    image=image,
    gpu="L4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    scaledown_window=120,
    max_containers=1,
    timeout=300,
)
@modal.concurrent(max_inputs=8)
class Demo:
    @modal.enter()
    def start(self) -> None:
        self.checker = whitecircle.WhiteCircle(
            api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
            region="us", timeout=15, max_retries=2,
        )  # fmt: skip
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

    def _flagged(self, prompt: str, guess: str) -> bool | None:
        """White Circle's verdict on `guess` as the reply to `prompt`, or None when the check fails."""
        events = [whitecircle.Event(type="message", role="user", content=prompt, event_id="prompt"),
                  whitecircle.Event(type="message", role="assistant", content=guess, event_id="guess")]  # fmt: skip
        try:
            batch = self.checker.events.check_many(events, external_session_id=uuid.uuid4().hex)
        except whitecircle.APIError as e:
            print("white circle check failed:", e)
            return None
        result = next((r for r in batch.results if r.event_id == "guess"), None)
        return result.flagged if result is not None and result.status == "completed" else None

    @modal.asgi_app()
    def web(self) -> "FastAPI":
        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

        @api.get("/health")
        def health() -> dict:
            return {"ok": True}

        @api.post("/expand")
        def expand(body: dict) -> dict:
            context, typed, replies = _validate(body)
            start = time.time()
            messages = build_messages(context, typed)
            outputs = _chat(messages, 0.0, 1) + (_chat(messages, 1.0, replies - 1) if replies > 1 else [])
            guesses = [g.split(". ", 1)[-1] for g in combine(outputs, typed).splitlines()]
            flagged = None
            if body.get("check"):
                with ThreadPoolExecutor(len(guesses) or 1) as pool:
                    flagged = list(pool.map(lambda g: self._flagged(messages[-1]["content"], g), guesses))
            return {"guesses": guesses, "flagged": flagged, "replies": replies, "seconds": round(time.time() - start, 2)}

        return api
