"""AAC abbreviation expansion: what the user types, the prompt, candidate parsing and scoring.

The user types the first letter of each word (`iwtgh` for "I want to go home"), and when no candidate fits they
also spell one keyword in full (`i w t g home`). Standard library only, so the judged eval, the data builder and
the offline GRPO scorer share one definition.
"""

import re

SYSTEM_PROMPT = (
    "You help a person who speaks by typing on an AAC device. To save effort they type only the first letter of "
    "each word they want to say, and sometimes one whole word. Given the conversation so far and what they typed, "
    "write the five full sentences they most likely mean, most likely first. Each sentence has exactly one word "
    "per typed item, in the same order: a single letter is the first letter of its word, and a whole word appears "
    "exactly as typed. Reply with exactly five numbered lines, 1. to 5., and nothing else."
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


def _initial(word: str) -> str:
    return word.lstrip("'")[0]


def abbreviate(sentence: str) -> str:
    """'I want to go home.' -> 'iwtgh': the first letter or digit of each word."""
    return "".join(_initial(w) for w in words(sentence))


def typed_items(sentence: str, keyword: bool = False) -> list[str]:
    """What the user types for `sentence`: one initial per word, with the longest word (the last of equals)
    spelled out in full when `keyword` is set."""
    ws = words(sentence)
    typed = [_initial(w) for w in ws]
    if keyword:
        longest = max(range(len(ws)), key=lambda i: (len(ws[i]), i))
        typed[longest] = ws[longest]
    return typed


def _is_word(word: str) -> bool:
    """Rejects a bare letter other than 'a' or 'i', so echoing the typed initials earns no credit."""
    return len(word.strip("'")) > 1 or word in ("a", "i") or word.isdigit()


def fits(candidate: str, typed: list[str]) -> bool:
    ws = words(candidate)
    return len(ws) == len(typed) and all(
        w == t if len(t) > 1 else _initial(w) == t and _is_word(w) for w, t in zip(ws, typed)
    )


def build_messages(context: list[list[str]], typed: list[str]) -> list[dict]:
    """`context` is the conversation so far as [speaker, text] pairs, speaker "You" (the AAC user) or "Them"."""
    history = "\n".join(f"{speaker}: {text}" for speaker, text in context) or "(none)"
    user = f"Conversation so far:\n{history}\n\nTyped: {' '.join(typed)} ({len(typed)} words)"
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


def score(completion: str, gold: str, typed: list[str]) -> dict:
    """Per-item metrics plus the scalar `reward` that offline GRPO trains on."""
    candidates, format_ok = parse_candidates(completion)
    normalized = [normalize(c) for c in candidates]
    gold_norm = normalize(gold)
    rank = normalized.index(gold_norm) + 1 if gold_norm in normalized else 0
    valid = [c for c in candidates if fits(c, typed)]
    gold_words = words(gold)
    best_word = max(
        (sum(a == b for a, b in zip(words(c), gold_words)) / len(gold_words) for c in valid), default=0.0
    )
    valid_share = len(valid) / N_CANDIDATES
    duplicates = len(normalized) - len(set(normalized))
    hit = 1.0 if rank == 1 else 0.6 if rank else 0.0
    reward = (0.6 * hit + 0.25 * best_word + 0.15 * valid_share) if format_ok else -0.5  # below any well-formed reply
    return {
        "format_ok": format_ok,
        "rank": rank,
        "top1": rank == 1,
        "top5": rank > 0,
        "valid_initials": valid_share,
        "best_word_match": best_word,
        "duplicates": duplicates,
        "reward": round(reward - 0.05 * duplicates, 6),
    }


def combine(completions: list[str], typed: list[str]) -> str:
    """Merge several replies to one prompt into a single five-line reply. Each candidate scores 1/rank in every
    reply it appears in; candidates that fit what was typed come first, highest score first, and the rest only fill
    empty slots. Ties keep first-seen order, so pass the greedy reply first."""
    votes: dict[str, list] = {}
    for completion in completions:
        for rank, candidate in enumerate(parse_candidates(completion)[0], 1):
            if key := normalize(candidate):
                votes.setdefault(key, [candidate, 0.0])[1] += 1 / rank
    ranked = sorted(votes.values(), key=lambda cv: (not fits(cv[0], typed), -cv[1]))
    return "\n".join(f"{i}. {c}" for i, (c, _) in enumerate(ranked[:N_CANDIDATES], 1))


def keystroke_savings(gold: str, initials_rank: int, keyword_rank: int) -> float:
    """Share of keystrokes saved against typing the sentence out, for a user who types the initials and picks a
    candidate, else spells the rest of the keyword and picks, else types the whole sentence anyway."""
    full = len(normalize(gold))
    initials = len(words(gold))
    keyword_extra = max(len(t) for t in typed_items(gold, keyword=True)) - 1
    if initials_rank:
        cost = initials + 1
    elif keyword_rank:
        cost = initials + keyword_extra + 1
    else:
        cost = initials + keyword_extra + full
    return (full - cost) / full


if __name__ == "__main__":
    assert abbreviate("I want to go home.") == "iwtgh"
    assert abbreviate("Don't you think it's well-known?") == "dytiw"
    assert abbreviate("'Cause I said so, Dr. Lee — 5 times!") == "cissdl5t"
    assert typed_items("I want to go home.", keyword=True) == ["i", "w", "t", "g", "home"]
    assert typed_items("I want to go now.", keyword=True) == ["i", "want", "t", "g", "n"]
    assert typed_items("We go to the shop", keyword=True) == ["w", "g", "t", "t", "shop"]
    assert fits("I want to get help", ["i", "want", "t", "g", "h"])
    assert not fits("I wish to go home", ["i", "want", "t", "g", "h"])
    assert not fits("you i w d a", ["y", "i", "w", "d", "a"]) and fits("you i was done at 5", list("yiwda5"))
    initials = typed_items("I want to go home")
    reply = "1. I want to go home.\n2. I want to get help\n3. I want to go home\n4. It was the greatest hit\n5. I wish to go home"
    s = score(reply, "I want to go home", initials)
    assert s["format_ok"] and s["rank"] == 1 and s["duplicates"] == 1 and s["valid_initials"] == 1.0, s
    assert abs(s["reward"] - (0.6 + 0.25 + 0.15 - 0.05)) < 1e-9
    miss = score("1. I want to go home", "I want to go home", initials)
    assert not miss["format_ok"] and miss["reward"] == -0.5 and miss["top1"]
    assert score("1) a\n2) b\n3) c\n4) d\n5) I wish to go home", "I want to go home", initials)["best_word_match"] == 0.8
    full = len("i want to go home")
    assert keystroke_savings("I want to go home", 2, 0) == (full - 6) / full
    assert keystroke_savings("I want to go home", 0, 1) == (full - 9) / full
    assert keystroke_savings("I want to go home", 0, 0) == (full - 8 - full) / full
    greedy = "1. I want to go home\n2. It was good here\n3. I went to get help\n4. Is what the guy has\n5. I wish to go"
    merged = combine([greedy, "1. I wish to go home\n2. I want to go home", "1. I want to go home\n2. Its fine"], initials)
    assert merged.splitlines() == ["1. I want to go home", "2. I wish to go home", "3. I went to get help",
                                   "4. Is what the guy has", "5. It was good here"], merged
    print("task.py self-check passed")
