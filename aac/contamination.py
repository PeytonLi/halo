"""Check that no dev or eval sentence leaks from the train prompts. Standard library only.

    python aac/contamination.py train_prompts.jsonl aac/data/eval.jsonl aac/data/dev.jsonl

Counts items whose normalized gold equals a train gold, and items of 8+ words whose gold shares an 8-word run
with any train gold or context turn. SODA is formulaic, so stock phrases ("what kind of books do you like to
read") make up most shared runs; dialogue-level splits keep whole conversations apart.
"""

import json
import sys

from task import normalize

N = 8


def grams(text: str) -> set[tuple[str, ...]]:
    ws = normalize(text).split()
    return {tuple(ws[i : i + N]) for i in range(len(ws) - N + 1)} or {tuple(ws)}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    train = load(sys.argv[1])
    train_text = [item["gold"] for item in train] + [turn for item in train for _, turn in item["context"]]
    golds = {normalize(item["gold"]) for item in train}
    contexts = "\n".join(normalize(turn) for item in train for _, turn in item["context"])
    train_grams = set().union(*(grams(t) for t in train_text))
    for path in sys.argv[2:]:
        items = load(path)
        exact = [i["id"] for i in items if normalize(i["gold"]) in golds]
        overlap = [i["id"] for i in items if len(normalize(i["gold"]).split()) >= N and grams(i["gold"]) & train_grams]
        print(json.dumps({"file": path, "items": len(items), "exact_gold": len(exact),
                          f"shared_{N}gram": len(overlap), "examples": (exact + overlap)[:5]}))


if __name__ == "__main__":
    main()
