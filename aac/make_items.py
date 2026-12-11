"""Build AAC expansion items: SODA train prompts and dev pool, and held-out eval pools from SODA's test split
and AACConversations' English test split (simulated AAC-user turns).

Splits follow SODA's own dialogue-level splits (train / validation / test), at most one item per dialogue,
and every eval or dev sentence whose normalized text occurs in the train items is dropped.

    python aac/make_items.py --out_dir /tmp/aac-items
"""

import argparse
import ast
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from task import abbreviate, normalize, words

SODA = "allenai/soda"
AAC_CONVERSATIONS = "willwade/AACConversations"
_INNER_SENTENCE_END = re.compile(r"[.!?]\s+\S")
CONTEXT_TURNS = 3
_FIRST_PERSON = {"I", "I'm", "I'll", "I've", "I'd", "I’m", "I’ll", "I’ve", "I’d"}


def _is_usable_reply(text: str) -> bool:
    """One sentence with no glued ellipsis and no capitalized word after the first, which in SODA is
    almost always a character's name that no initials could recover."""
    text = text.strip()
    rest = text.split()[1:]
    return (
        not _INNER_SENTENCE_END.search(text)
        and "..." not in text
        and "…" not in text
        and not any(w[0].isupper() and w.rstrip(".,!?;:") not in _FIRST_PERSON for w in rest)
    )


def _items(split: str, n: int, min_words: int, max_words: int, seed: int, pool: str) -> list[dict]:
    """At most one reply per dialogue, one sentence of the given length, with up to 3 turns before it."""
    rng = random.Random(seed)
    stream = load_dataset(SODA, split=split, streaming=True).shuffle(seed=seed, buffer_size=20_000)
    items = []
    for row in stream:
        turns = row["dialogue"]
        replies = [
            i
            for i in range(1, len(turns))
            if _is_usable_reply(turns[i])
            and min_words <= len(words(turns[i])) <= max_words
            and len(words(turns[i - 1])) <= 60
        ]
        if not replies:
            continue
        i = rng.choice(replies)
        # SODA's two speakers alternate, so the turn just before the reply is the partner's.
        context = [["Them" if (i - j) % 2 else "You", turns[j].strip()] for j in range(max(0, i - CONTEXT_TURNS), i)]
        items.append(
            {
                "id": f"soda-{split}-{row['original_index']}",
                "pool": pool,
                "context": context,
                "gold": turns[i].strip(),
                "abbreviation": abbreviate(turns[i]),
            }
        )
        if len(items) == n:
            return items
    raise ValueError(f"{SODA}:{split} yielded {len(items)} of {n} items")


def _aac_items(n: int, seed: int, split: str = "test", every_turn: bool = False) -> list[dict]:
    """One AAC-user turn per English conversation of an AACConversations split (each usable turn with
    `every_turn`), with up to 3 turns before it."""
    rows = load_dataset(AAC_CONVERSATIONS, split=split).filter(lambda r: r["language_code"].startswith("en"))
    items, seen = [], set()
    for row in rows.shuffle(seed=seed):
        key = (row["language_code"], row["conversation_id"])
        speakers = ast.literal_eval(row["context_speakers"])
        utterances = ast.literal_eval(row["context_utterances"])
        gold = row["utterance"].strip()
        if key in seen or not utterances or not _is_usable_reply(gold) or not 3 <= len(words(gold)) <= 25:
            continue
        if not every_turn:
            seen.add(key)
        items.append(
            {
                "id": f"aac-{row['language_code']}-{row['conversation_id']}-{row['turn_number']}",
                "pool": "aac",
                "context": [
                    ["You" if who == row["speaker"] else "Them", text.strip()]
                    for who, text in zip(speakers[-CONTEXT_TURNS:], utterances[-CONTEXT_TURNS:])
                ],
                "gold": gold,
                "abbreviation": abbreviate(gold),
            }
        )
        if len(items) == n:
            return items
    return items


def mix(long: list[dict], short: list[dict], seed: int) -> list[dict]:
    """Long prompts shuffled with as many short ones, so later rounds keep practicing the short sentences."""
    rows = long + short[: len(long)]
    random.Random(seed).shuffle(rows)
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} rows")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_train", type=int, default=20_000)
    parser.add_argument("--n_dev", type=int, default=800)
    parser.add_argument("--n_eval", type=int, default=2_000)
    parser.add_argument("--n_eval_long", type=int, default=1_000)
    parser.add_argument("--n_eval_aac", type=int, default=1_000)
    parser.add_argument("--n_train_long", type=int, default=6_000)
    parser.add_argument("--n_dev_long", type=int, default=300)
    parser.add_argument("--n_dev_aac", type=int, default=300)
    parser.add_argument("--n_train_aac", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = _items("train", args.n_train, 3, 12, args.seed, "soda")
    dev = _items("validation", args.n_dev, 3, 12, args.seed, "soda")
    evaluation = _items("test", args.n_eval, 3, 12, args.seed, "soda") + _items(
        "test", args.n_eval_long, 13, 25, args.seed + 1, "soda-long"
    ) + _aac_items(args.n_eval_aac, args.seed)

    seen = {normalize(item["gold"]) for item in train}
    for name, rows in (("dev", dev), ("eval", evaluation)):
        kept = []
        for item in rows:
            key = normalize(item["gold"])
            if key not in seen:
                kept.append(item)
                seen.add(key)
        print(f"{name}: dropped {len(rows) - len(kept)} items that repeat a train or earlier item")
        rows[:] = kept

    # Long (13-25 word) train prompts and dev items, added after the first rounds trained on short ones only. They are
    # deduplicated against everything above instead of the other way round, so dev and eval stay as they were.
    train_long = _items("train", args.n_train_long, 13, 25, args.seed + 2, "soda-long")
    dev_long = _items("validation", args.n_dev_long, 13, 25, args.seed + 1, "soda-long")
    # AAC-user turns from the train split (the eval's come from test), to choose checkpoints off SODA's style.
    # AACConversations reuses conversation ids across its splits, so turns of an eval conversation are left out.
    eval_conversations = {item["id"].rsplit("-", 1)[0] for item in evaluation if item["pool"] == "aac"}
    dev_aac = [
        item for item in _aac_items(3 * args.n_dev_aac, args.seed, split="train")
        if item["id"].rsplit("-", 1)[0] not in eval_conversations
    ][: args.n_dev_aac]
    held_out = eval_conversations | {item["id"].rsplit("-", 1)[0] for item in dev_aac}
    train_aac = list({  # one prompt per distinct sentence
        normalize(item["gold"]): item
        for item in reversed(_aac_items(args.n_train_aac, args.seed, split="train", every_turn=True))
        if item["id"].rsplit("-", 1)[0] not in held_out
    }.values())[::-1]
    for name, rows in (("train_long", train_long), ("dev_long", dev_long), ("dev_aac", dev_aac), ("train_aac", train_aac)):
        kept = [item for item in rows if normalize(item["gold"]) not in seen]
        seen |= {normalize(item["gold"]) for item in kept}
        print(f"{name}: dropped {len(rows) - len(kept)} items that repeat an earlier item")
        rows[:] = kept

    _write(args.out_dir / "train_prompts.jsonl", train)
    _write(args.out_dir / "dev.jsonl", dev)
    _write(args.out_dir / "eval.jsonl", evaluation)
    _write(args.out_dir / "train_prompts_long.jsonl", train_long)
    _write(args.out_dir / "dev_long.jsonl", dev_long)
    _write(args.out_dir / "dev_aac.jsonl", dev_aac)
    _write(args.out_dir / "train_prompts_aac.jsonl", train_aac)
    _write(args.out_dir / "train_prompts_mix.jsonl", mix(train_long, train, args.seed))


if __name__ == "__main__":
    main()
