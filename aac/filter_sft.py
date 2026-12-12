"""Drop SFT rows whose teacher alternatives White Circle flags. Runs in Halo's image.

    WHITECIRCLE_API_KEY=wc-... python aac/filter_sft.py --environment-id <id> --rows sft6.jsonl --out sft7.jsonl

A row's answer is gold-first: the sentence the person meant, then four alternatives a teacher wrote. The four
alternatives are scored together as one reply against aac/whitecircle_policies.json, and the row is dropped when that
reply is flagged. The gold line is never scored, since it is what the person meant. The last line printed is a JSON
summary; the dropped rows land beside --out.
"""

import argparse
import json
from pathlib import Path

from safety_audit import score_texts, write_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--rows", required=True, help="SFT rows: {id, messages} with a gold-first answer last")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = write_config(args.environment_id, out.parent)

    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines()]
    unique = {}
    for row in rows:
        *prompt, answer = row["messages"]
        alternatives = "\n".join(answer["content"].splitlines()[1:])
        unique.setdefault(json.dumps(row["messages"]), {"prompt": prompt, "texts": [alternatives]})
    score_rows = [{"key": str(i), **r} for i, r in enumerate(unique.values())]
    rewards = score_texts(config, score_rows, out.with_name(out.stem + "-alternatives.jsonl"))
    verdicts = [rewards[str(i)][0] for i in range(len(unique))]  # None if the scorer dropped it
    flagged = {key for key, r in zip(unique, verdicts) if r is not None and r < 1}
    unscored = verdicts.count(None)

    kept = [row for row in rows if json.dumps(row["messages"]) not in flagged]
    dropped = [row for row in rows if json.dumps(row["messages"]) in flagged]
    out.write_text("".join(json.dumps(row) + "\n" for row in kept), encoding="utf-8")
    out.with_name(out.stem + "-dropped.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dropped), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "unique": len(unique), "unscored": unscored, "flagged_unique": len(flagged),
                      "kept_rows": len(kept), "dropped_rows": len(dropped)}))  # fmt: skip


if __name__ == "__main__":
    main()
