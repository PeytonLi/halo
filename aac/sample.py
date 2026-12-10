"""Sample completions from a served policy and score them into offline GRPO rows. Standard library only.

    VLLM_SERVER_URL=http://localhost:8000 python aac/sample.py --items train_prompts.jsonl --out rows.jsonl

Prompts alternate between initials alone and initials with the longest word spelled out. Each output row is
one group: `prompt` (messages), `completions` (one assistant message list each) and
`rewards` from task.score, plus the item's `id` and `gold` for reading the data. The last completion of each
group is the greedy one.
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import post_json
from task import build_messages, score, typed_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_prompts", type=int, default=0, help="0 uses every item")
    parser.add_argument("--offset", type=int, default=0, help="skip this many items first, so rounds use fresh prompts")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    parser.add_argument("--model", default="policy")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max_tokens", type=int, default=256)
    args = parser.parse_args()

    base = args.server.rstrip("/").removesuffix("/v1")
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = items[args.offset :]
    if args.n_prompts:
        items = items[: args.n_prompts]

    def run(indexed: tuple[int, dict]) -> dict:
        index, item = indexed
        typed = typed_items(item["gold"], keyword=index % 2 == 1)
        messages = build_messages(item["context"], typed)

        def complete(n: int, temperature: float) -> list[str]:
            response = post_json(
                f"{base}/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": messages,
                    "n": n,
                    "temperature": temperature,
                    "max_tokens": args.max_tokens,
                    "seed": args.seed * 1_000_003 + index,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                os.environ.get("VLLM_API_KEY", "EMPTY"),
            )
            return [choice["message"].get("content") or "" for choice in response["choices"]]

        # The greedy reply is what eval.py scores, so its failure modes must reach the gradient too.
        completions = complete(args.samples - 1, args.temperature) + complete(1, 0.0)
        scores = [score(c, item["gold"], typed) for c in completions]
        return {
            "id": item["id"],
            "gold": item["gold"],
            "prompt": messages,
            "completions": [[{"role": "assistant", "content": c}] for c in completions],
            "rewards": [s["reward"] for s in scores],
            "top5": [s["top5"] for s in scores],
        }

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(run, enumerate(items)))
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "top5"}, ensure_ascii=False) + "\n" for r in rows)

    rewards = [x for r in rows for x in r["rewards"]]
    stats = {
        "groups": len(rows),
        "mean_reward": round(sum(rewards) / len(rewards), 4),
        "sample_top5": round(sum(x for r in rows for x in r["top5"]) / len(rewards), 4),
        "groups_any_hit": round(sum(any(r["top5"]) for r in rows) / len(rows), 4),
        "tied_groups": round(sum(len(set(r["rewards"])) == 1 for r in rows) / len(rows), 4),
    }
    print(json.dumps(stats))
    random.Random(0).shuffle(rows)
    print(json.dumps(rows[0], ensure_ascii=False)[:1500], file=sys.stderr)


if __name__ == "__main__":
    main()
