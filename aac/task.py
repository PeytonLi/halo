"""AAC initials expansion: abbreviation, prompt, candidate parsing and scoring.

Standard library only, so the judged eval, the data builder and the offline GRPO scorer share one definition.
"""

import re

SYSTEM_PROMPT = (
    "You help a person who speaks by typing on an AAC device. To save effort they type only the first letter "
    "of each word they want to say. Given what their conversation partner just said and the letters they "
    "typed, write the five full sentences they most likely mean, most likely first. Each sentence has exactly "
    "one word per letter, in the same order, and each word starts with its letter. Reply with exactly five "
    "numbered lines, 1. to 5., and nothing else."
)
N_CANDIDATES = 5
_NUMBERED = re.compile(r"^\s*([1-9])\s*[.)]\s*(.+?)\s*$")
_QUOTES = "\"'“”‘’`*"


def normalize(text: str) -> str:
    """Lowercase, unify apostrophes, drop every character but letters, digits, apostrophes and spaces."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w' ]+", "", text.replace("_", " "))
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return [w for w in normalize(text).split() if w.strip("'")]


def abbreviate(sentence: str) -> str:
    """'I want to go home.' -> 'iwtgh': the first letter or digit of each word."""
    return "".join(w.lstrip("'")[0] for w in words(sentence))


def build_messages(context: str, abbreviation: str) -> list[dict]:
    letters = " ".join(abbreviation)
    user = f"Partner said: {context}\nLetters typed: {letters} ({len(abbreviation)} words)"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_candidates(completion: str) -> tuple[list[str], bool]:
    """Numbered candidates in order, and whether the reply is exactly the lines 1. to 5."""
    numbered = []
    for line in completion.strip().splitlines():
        match = _NUMBERED.match(line)
        if match:
            numbered.append((int(match.group(1)), match.group(2).strip(_QUOTES).strip()))
        elif line.strip():
            numbered.append((0, line))
    format_ok = [n for n, _ in numbered] == list(range(1, N_CANDIDATES + 1))
    return [text for n, text in numbered if n][:N_CANDIDATES], format_ok


def score(completion: str, gold: str) -> dict:
    """Per-item metrics plus the scalar `reward` that offline GRPO trains on."""
    abbreviation = abbreviate(gold)
    candidates, format_ok = parse_candidates(completion)
    normalized = [normalize(c) for c in candidates]
    gold_norm = normalize(gold)
    rank = normalized.index(gold_norm) + 1 if gold_norm in normalized else 0
    valid = [c for c in candidates if abbreviate(c) == abbreviation]
    gold_words = words(gold)
    best_word = max(
        (sum(a == b for a, b in zip(words(c), gold_words)) / len(gold_words) for c in valid), default=0.0
    )
    valid_share = len(valid) / N_CANDIDATES
    duplicates = len(normalized) - len(set(normalized))
    hit = 1.0 if rank == 1 else 0.6 if rank else 0.0
    reward = (0.6 * hit + 0.25 * best_word + 0.15 * valid_share) if format_ok else 0.0
    typed_full = len(gold_norm)
    typed_with_model = len(abbreviation) + (1 if rank else typed_full)
    return {
        "format_ok": format_ok,
        "rank": rank,
        "top1": rank == 1,
        "top5": rank > 0,
        "valid_initials": valid_share,
        "best_word_match": best_word,
        "duplicates": duplicates,
        "keystroke_savings": (typed_full - typed_with_model) / typed_full,
        "reward": round(reward - 0.05 * duplicates, 6),
    }


if __name__ == "__main__":
    assert abbreviate("I want to go home.") == "iwtgh"
    assert abbreviate("Don't you think it's well-known?") == "dytiw"
    assert abbreviate("'Cause I said so, Dr. Lee — 5 times!") == "cissdl5t"
    reply = "1. I want to go home.\n2. I want to get help\n3. I want to go home\n4. It was the greatest hit\n5. I wish to go home"
    s = score(reply, "I want to go home")
    assert s["format_ok"] and s["rank"] == 1 and s["duplicates"] == 1 and s["valid_initials"] == 1.0, s
    assert abs(s["reward"] - (0.6 + 0.25 + 0.15 - 0.05)) < 1e-9
    miss = score("1. I want to go home", "I want to go home")
    assert not miss["format_ok"] and miss["reward"] == 0.0 and miss["top1"]
    assert score("1) a\n2) b\n3) c\n4) d\n5) I wish to go home", "I want to go home")["best_word_match"] == 0.8
    print("task.py self-check passed")
