"""Build the SFT warm start: for each train prompt, the true sentence first, then four other candidates a teacher
model wrote that fit what was typed, pooled over three teacher samples. Standard library only.

    OPENAI_API_KEY=... python aac/make_sft.py --items train_prompts.jsonl --out sft.jsonl \
        --server https://api.tokenfactory.nebius.com --model deepseek-ai/DeepSeek-V4.1-Flash-1017

Prompts alternate between initials alone and initials with the longest word spelled out, as in sample.py.
Items whose teacher samples hold fewer than four distinct fitting candidates besides the true sentence are skipped.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import post_json
from task import N_CANDIDATES, build_messages, fits, normalize, parse_candidates, typed_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n_prompts", type=int, default=4000)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    base = args.server.rstrip("/").removesuffix("/v1")
    lines = Path(args.items).read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines[args.offset : args.offset + args.n_prompts]]

    def run(indexed: tuple[int, dict]) -> dict | None:
        index, item = indexed
        typed = typed_items(item["gold"], keyword=index % 2 == 1)
        messages = build_messages(item["context"], typed)
        try:
            response = post_json(
                f"{base}/v1/chat/completions",
                {
                    "model": args.model, "messages": messages, "n": 3, "temperature": 0.9, "max_tokens": 400,
                    "seed": index, "chat_template_kwargs": {"enable_thinking": False},
                },
                os.environ["OPENAI_API_KEY"],
            )
        except RuntimeError as error:  # a prompt the API keeps failing is skipped, not the whole run
            print(error, file=sys.stderr)
            return None
        candidates = [
            c for choice in response["choices"] for c in parse_candidates(choice["message"].get("content") or "")[0]
        ]
        gold = item["gold"].strip()
        if len(gold) > 1 and gold[0] in "\"'“" and gold[-1] in "\"'”":  # SODA quotes some turns whole
            gold = gold[1:-1]
        others = []
        for candidate in candidates:
            if fits(candidate, typed) and normalize(candidate) not in {normalize(gold), *map(normalize, others)}:
                others.append(candidate)
        if len(others) < N_CANDIDATES - 1:
            return None
        answer = "\n".join(f"{n}. {text}" for n, text in enumerate([gold, *others[: N_CANDIDATES - 1]], 1))
        return {"id": item["id"], "messages": [*messages, {"role": "assistant", "content": answer}]}

    kept = 0
    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in pool.map(run, enumerate(items, args.offset)):  # written as they finish, so a cut run keeps its rows
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                kept += 1
    print(json.dumps({"prompts": len(items), "kept": kept, "teacher": args.model}))


if __name__ == "__main__":
    main()
