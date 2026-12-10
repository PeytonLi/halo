"""General-ability check: GSM8K test accuracy of a served model, to show AAC training left math reasoning intact.
Standard library only.

    VLLM_SERVER_URL=http://localhost:8000 python aac/general_check.py --n 300

Questions go in as a plain user turn (no AAC system prompt), greedy with thinking off; the last number in the reply
is compared with the reference answer. The last line printed is a JSON summary.
"""

import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from eval import post_json

ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset={}&length=100"
INSTRUCTION = "\n\nSolve this step by step, then give the final answer as a number on the last line."


def _number(text: str) -> str | None:
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else None


def _same(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    parser.add_argument("--model", default="policy")
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()

    rows = []
    for offset in range(0, args.n, 100):
        with urllib.request.urlopen(ROWS_URL.format(offset), timeout=60) as response:
            rows += [r["row"] for r in json.load(response)["rows"]]
    rows = rows[: args.n]
    base = args.server.rstrip("/").removesuffix("/v1")

    def solve(row: dict) -> bool:
        reply = post_json(
            f"{base}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": row["question"] + INSTRUCTION}],
                "temperature": 0.0,
                "max_tokens": 768,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            os.environ.get("VLLM_API_KEY", "EMPTY"),
        )["choices"][0]["message"].get("content") or ""
        return _same(_number(reply), row["answer"].split("####")[-1].strip().replace(",", ""))

    with ThreadPoolExecutor(args.concurrency) as pool:
        correct = list(pool.map(solve, rows))
    print(json.dumps({"benchmark": "gsm8k-test", "n": len(correct), "accuracy": round(sum(correct) / len(correct), 4)}))


if __name__ == "__main__":
    assert _number("so 3 + 4 = 7.\nFinal answer: 1,234") == "1234" and _same("18.0", "18") and not _same(None, "1")
    main()
