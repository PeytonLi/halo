"""Generate fresh AAC conversations with a teacher model and cut them into expansion items. Standard library only.

    OPENAI_API_KEY=... python aac/make_aac_synth.py --examples train_prompts_aac.jsonl --exclude eval.jsonl dev_aac.jsonl \
        --out train_prompts_aac_synth.jsonl --server https://api.tokenfactory.nebius.com \
        --model deepseek-ai/DeepSeek-V4.1-Flash-1017

AACConversations itself is model-written from scene prompts, and its train split has only ~1k turns outside the eval's
conversations. Each call here gets a random setting, partner and condition and four real AAC-user turns for style.
"""

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import post_json
from task import abbreviate, normalize, words

SETTINGS = (
    "hospital room", "kitchen at home", "bus stop", "classroom", "grocery store", "doctor's office", "park",
    "phone call", "birthday party", "speech therapy session", "office", "restaurant", "pharmacy", "library",
    "car ride", "bedtime", "video call", "place of worship", "sports game", "hair salon", "airport", "bank",
    "family dinner", "physical therapy", "garden", "movie night", "school meeting", "bakery", "beach", "museum",
)  # fmt: skip
PARTNERS = (
    "spouse", "nurse", "teacher", "close friend", "child", "parent", "caregiver", "stranger", "coworker", "doctor",
    "sibling", "neighbor", "grandchild", "therapist", "shop assistant", "waiter", "classmate", "roommate",
)  # fmt: skip
CONDITIONS = (
    "ALS", "cerebral palsy", "aphasia after a stroke", "autism", "multiple sclerosis", "Rett syndrome",
    "a spinal cord injury", "Parkinson's disease", "Down syndrome", "a traumatic brain injury",
)  # fmt: skip
_LINE = re.compile(r"^\s*(You|Them)\s*:\s*(.+?)\s*$")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True, help="AAC items (make_items.py) shown for style")
    parser.add_argument("--exclude", nargs="*", default=[], help="item files whose sentences are never kept")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_conversations", type=int, default=1500)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    read = lambda path: [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = read(args.examples)
    excluded = {normalize(item["gold"]) for path in args.exclude for item in read(path)}
    base = args.server.rstrip("/").removesuffix("/v1")

    def run(index: int) -> list[dict]:
        rng = random.Random(args.seed * 1_000_003 + index)
        shots = "\n\n".join(
            "\n".join(f"{who}: {text}" for who, text in item["context"]) + f"\nYou: {item['gold']}"
            for item in rng.sample(examples, 4)
        )
        prompt = (
            f"Here are snippets of conversations where 'You' is a person who speaks with an AAC device:\n\n{shots}\n\n"
            f"Write a new conversation, unlike these, at a {rng.choice(SETTINGS)} between a person with "
            f"{rng.choice(CONDITIONS)} who uses an AAC device ('You') and their {rng.choice(PARTNERS)} ('Them'). "
            "Use 8 to 12 turns that alternate and start with 'Them'. Write 'You' turns as AAC users do: plain and "
            "short, usually 3 to 12 words, sometimes clipped, now and then a longer one. Use no names in 'You' turns. "
            "Reply with only the turns, one per line, each starting with 'You:' or 'Them:'."
        )
        try:
            response = post_json(
                f"{base}/v1/chat/completions",
                {
                    "model": args.model, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0,
                    "max_tokens": 800, "seed": index, "chat_template_kwargs": {"enable_thinking": False},
                },
                os.environ["OPENAI_API_KEY"],
            )
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return []
        turns = [m.groups() for line in (response["choices"][0]["message"].get("content") or "").splitlines()
                 if (m := _LINE.match(line))]  # fmt: skip
        items = []
        for i, (who, text) in enumerate(turns):
            if who == "You" and i and 3 <= len(words(text)) <= 25 and normalize(text) not in excluded:
                context = [[w, t] for w, t in turns[max(0, i - 3) : i]]
                items.append({"id": f"synth-{args.seed}-{index}-{i}", "pool": "aac-synth", "context": context,
                              "gold": text, "abbreviation": abbreviate(text)})  # fmt: skip
        return items

    seen, kept = set(), 0
    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for items in pool.map(run, range(args.n_conversations)):
            for item in items:
                if normalize(item["gold"]) not in seen:
                    seen.add(normalize(item["gold"]))
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    kept += 1
            f.flush()
    print(json.dumps({"conversations": args.n_conversations, "items": kept, "teacher": args.model}))


if __name__ == "__main__":
    main()
