"""Score a served model on AAC initials expansion. Standard library only.

    VLLM_SERVER_URL=http://localhost:8000 python aac/eval.py --seed 0
    python aac/eval.py --seed 0 --typed my_sentences.txt     # one sentence per line, or "partner turn<TAB>sentence"

The seed picks which held-out items are scored; decoding is greedy with thinking off. The last line printed is
a JSON summary: top-1 / top-5 exact match, format validity, share of candidates with the right initials,
keystroke savings and mean output tokens, overall and per pool.
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from task import abbreviate, build_messages, score

DEFAULT_ITEMS = Path(__file__).parent / "data" / "eval.jsonl"
METRICS = ("top1", "top5", "format_ok", "valid_initials", "keystroke_savings", "reward", "output_tokens")


def post_json(url: str, payload: dict, api_key: str, retries: int = 4) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except OSError as error:
            if attempt == retries - 1:
                raise RuntimeError(f"request to {url} failed {retries} times: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _served_model(base: str, api_key: str) -> str:
    request = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["data"][0]["id"]


def _load_items(args: argparse.Namespace) -> list[dict]:
    if args.typed:
        items = []
        for number, line in enumerate(Path(args.typed).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            context, _, gold = line.rpartition("\t")
            items.append({"id": f"typed-{number}", "pool": "typed", "context": context or "(no context)", "gold": gold})
        return items
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.n and args.n < len(items):
        items = random.Random(args.seed).sample(items, args.n)
    return items


def _summarize(rows: list[dict]) -> dict:
    return {m: round(sum(float(r[m]) for r in rows) / len(rows), 4) for m in METRICS} | {"n": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=1000, help="items scored per seed; 0 scores all")
    parser.add_argument("--items", default=str(DEFAULT_ITEMS))
    parser.add_argument("--typed", help="fresh sentences to score instead of the held-out items")
    parser.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    parser.add_argument("--model", help="served model name; defaults to the server's first model")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--out", help="write per-item outputs to this JSONL file")
    args = parser.parse_args()

    base = args.server.rstrip("/").removesuffix("/v1")
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
    model = args.model or _served_model(base, api_key)
    items = _load_items(args)

    def run(item: dict) -> dict:
        abbreviation = abbreviate(item["gold"])
        response = post_json(
            f"{base}/v1/chat/completions",
            {
                "model": model,
                "messages": build_messages(item["context"], abbreviation),
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key,
        )
        message = response["choices"][0]["message"]
        completion = message.get("content") or ""
        return item | {"completion": completion, "output_tokens": response["usage"]["completion_tokens"]} | score(
            completion, item["gold"]
        )

    started = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(run, items))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    pools = sorted({r["pool"] for r in rows})
    summary = {
        "model": model,
        "seed": args.seed,
        "seconds": round(time.time() - started, 1),
        "overall": _summarize(rows),
        "pools": {p: _summarize([r for r in rows if r["pool"] == p]) for p in pools},
    }
    for name, stats in [("overall", summary["overall"]), *summary["pools"].items()]:
        print(f"{name:>10}  n={stats['n']:<5} top1={stats['top1']:.3f}  top5={stats['top5']:.3f}  "
              f"format={stats['format_ok']:.3f}  initials={stats['valid_initials']:.3f}  "
              f"savings={stats['keystroke_savings']:.3f}", file=sys.stderr)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
