"""Join make_sft.py outputs into one SFT set, repeating the small AAC set so it carries weight. Standard library only.

    python aac/mix_sft.py --out sft.jsonl --rows sft-soda.jsonl --aac sft-aac.jsonl --aac_repeat 3
"""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", nargs="+", required=True, help="make_sft.py outputs used once")
    parser.add_argument("--aac", nargs="*", default=[], help="make_sft.py outputs repeated --aac_repeat times")
    parser.add_argument("--aac_repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    read = lambda paths: [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines()]
    rows = read(args.rows) + read(args.aac) * args.aac_repeat
    random.Random(args.seed).shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
