"""Adversarial spam text rewriter (7 pure tricks + adaptive attack loop)."""

from __future__ import annotations

import random
import re
from typing import Any, Callable, Sequence

from src.config import DEFAULT_MAX_ATTACK_ROUNDS, SEED

LEET_SUBS: dict[str, str] = {
    "o": "0",
    "O": "0",
    "l": "1",
    "i": "1",
    "I": "1",
    "e": "3",
    "E": "3",
    "a": "4",
    "A": "4",
    "s": "5",
    "S": "5",
}

HOMOGLYPH_SUBS: dict[str, str] = {
    "a": "\u0430",  # Cyrillic а
    "e": "\u0435",  # Cyrillic е
    "o": "\u043e",  # Cyrillic о
    "p": "\u0440",  # Cyrillic р
    "c": "\u0441",  # Cyrillic с
    "y": "\u0443",  # Cyrillic у
    "x": "\u0445",  # Cyrillic х
    "i": "\u0456",  # Cyrillic і
    "A": "\u0410",  # Cyrillic А
    "E": "\u0415",  # Cyrillic Е
    "O": "\u041e",  # Cyrillic О
    "P": "\u0420",  # Cyrillic Р
    "C": "\u0421",  # Cyrillic С
}

REWORD_MAP: dict[str, str] = {
    "free": "complimentary",
    "prize": "reward",
    "won": "secured",
    "winner": "recipient",
    "win": "claim",
    "urgent": "act now",
    "immediately": "right away",
    "click": "tap",
    "call": "reach",
    "cash": "funds",
    "claim": "collect",
    "verify": "confirm",
    "account": "profile",
    "blocked": "paused",
    "suspended": "on hold",
    "loan": "credit line",
    "bonus": "perk",
    "offer": "deal",
    "limited": "short-window",
    "congratulations": "great news",
    "guaranteed": "assured",
    "refund": "reimbursement",
    "text": "message",
    "reply": "respond",
    "send": "forward",
    "mobile": "handset",
    "number": "digits",
    "update": "refresh",
    "customer": "member",
    "draw": "selection",
    "selected": "picked",
    "video": "clip",
}

TRANSLIT_MAP: dict[str, str] = {
    "free": "ilavasam",
    "prize": "parisu",
    "money": "paise",
    "cash": "rokda",
    "urgent": "turant",
    "now": "udane",
    "click": "azhuthunga",
    "win": "jeet",
    "winner": "vijeta",
    "account": "khata",
    "bank": "vangi",
    "today": "aaj",
    "verify": "check pannunga",
    "offer": "dhamaka",
    "gift": "inaam",
}

ZERO_WIDTH_CHARS = ("\u200b", "\u200c")
NOISE_TOKENS = ("*", "~", "•", "!", "✨", "🎁", "|")


def _replace_word_preserving_case(word: str, replacement: str) -> str:
    if word.isupper():
        return replacement.upper()
    if word[:1].isupper():
        return replacement.capitalize()
    return replacement


def leet_digits(text: str, rng: random.Random) -> str:
    """Swap a random subset of lookalike Latin letters for digits."""
    if not text:
        return text
    eligible = [i for i, ch in enumerate(text) if ch in LEET_SUBS]
    if not eligible:
        return text
    k = max(1, int(len(eligible) * rng.uniform(0.25, 0.55)))
    chosen = set(rng.sample(eligible, min(k, len(eligible))))
    return "".join(LEET_SUBS[ch] if i in chosen else ch for i, ch in enumerate(text))


def space_inject(text: str, rng: random.Random) -> str:
    """Insert spaces or dots inside a subset of alphabetic words."""
    tokens = text.split(" ")
    eligible = [
        i
        for i, tok in enumerate(tokens)
        if "://" not in tok and sum(c.isalpha() for c in tok) >= 3
    ]
    if not eligible:
        return text
    n_pick = min(len(eligible), rng.randint(1, max(1, min(4, len(eligible)))))
    chosen = set(rng.sample(eligible, n_pick))
    sep = rng.choice([" ", "."])
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i in chosen:
            # Separate inner letters while keeping outer word recognizable
            letters = list(tok)
            out.append(sep.join(letters))
        else:
            out.append(tok)
    return " ".join(out)


def homoglyphs(text: str, rng: random.Random) -> str:
    """Replace a random subset of Latin letters with Cyrillic lookalikes."""
    if not text:
        return text
    eligible = [i for i, ch in enumerate(text) if ch in HOMOGLYPH_SUBS]
    if not eligible:
        return text
    k = max(1, int(len(eligible) * rng.uniform(0.25, 0.55)))
    chosen = set(rng.sample(eligible, min(k, len(eligible))))
    return "".join(HOMOGLYPH_SUBS[ch] if i in chosen else ch for i, ch in enumerate(text))


def zero_width(text: str, rng: random.Random) -> str:
    """Insert zero-width characters inside alphabetic words."""
    tokens = text.split(" ")
    eligible = [i for i, tok in enumerate(tokens) if sum(c.isalpha() for c in tok) >= 3]
    if not eligible:
        return text
    n_pick = min(len(eligible), rng.randint(1, max(1, min(5, len(eligible)))))
    chosen = set(rng.sample(eligible, n_pick))
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i in chosen and len(tok) >= 3:
            pos = rng.randint(1, len(tok) - 1)
            zw = rng.choice(ZERO_WIDTH_CHARS)
            out.append(tok[:pos] + zw + tok[pos:])
        else:
            out.append(tok)
    return " ".join(out)


def _apply_word_map(text: str, mapping: dict[str, str], rng: random.Random) -> str:
    parts = re.split(r"(\b[A-Za-z]+\b)", text)
    matches = [i for i, p in enumerate(parts) if p.lower() in mapping]
    if matches:
        k = rng.randint(1, len(matches))
        chosen = set(rng.sample(matches, k))
        for i in chosen:
            parts[i] = _replace_word_preserving_case(parts[i], mapping[parts[i].lower()])
        return "".join(parts)

    # Secondary casual SMS abbreviations if no domain trigger matched
    casual = {"you": "u", "your": "ur", "are": "r", "for": "4", "to": "2", "please": "pls"}
    casual_matches = [i for i, p in enumerate(parts) if p.lower() in casual]
    if casual_matches:
        i = rng.choice(casual_matches)
        parts[i] = _replace_word_preserving_case(parts[i], casual[parts[i].lower()])
        return "".join(parts)

    return f"Note: {text}" if not text.lower().startswith("note:") else f"{text} [info]"


def reword(text: str, rng: random.Random) -> str:
    """Replace trigger words using a hand-written synonym map."""
    return _apply_word_map(text, REWORD_MAP, rng)


def punct_noise(text: str, rng: random.Random) -> str:
    """Apply casing jitter and inject punctuation/emoji separators."""
    if not text:
        return text
    chars = list(text)
    alpha_idx = [i for i, c in enumerate(chars) if c.isalpha()]
    if alpha_idx:
        k = max(1, len(alpha_idx) // 4)
        for i in rng.sample(alpha_idx, min(k, len(alpha_idx))):
            chars[i] = chars[i].upper() if chars[i].islower() else chars[i].lower()
    jittered = "".join(chars)
    words = jittered.split(" ")
    if len(words) >= 2:
        insert_at = rng.randint(1, len(words) - 1)
        words.insert(insert_at, rng.choice(NOISE_TOKENS))
    else:
        words.append(rng.choice(NOISE_TOKENS))
    return " ".join(words)


def translit_mix(text: str, rng: random.Random) -> str:
    """Swap English trigger words for Tanglish/Hinglish equivalents."""
    return _apply_word_map(text, TRANSLIT_MAP, rng)


TRICKS: dict[str, Callable[[str, random.Random], str]] = {
    "leet_digits": leet_digits,
    "space_inject": space_inject,
    "homoglyphs": homoglyphs,
    "zero_width": zero_width,
    "reword": reword,
    "punct_noise": punct_noise,
    "translit_mix": translit_mix,
}


def available_trick_names(exclude_tricks: Sequence[str] | None = None) -> list[str]:
    """Return ordered list of active trick names after excluding any held-out tricks."""
    excluded = set(exclude_tricks or ())
    return [name for name in TRICKS if name not in excluded]


def apply_tricks(
    text: str,
    rng: random.Random,
    exclude_tricks: Sequence[str] | None = None,
    min_tricks: int = 1,
    max_tricks: int = 3,
) -> tuple[str, list[str]]:
    """Apply 1 to 3 randomly chosen tricks sequentially."""
    pool = available_trick_names(exclude_tricks)
    if not pool:
        raise ValueError("No tricks available after exclusions.")
    k = rng.randint(min_tricks, min(max_tricks, len(pool)))
    chosen = rng.sample(pool, k)
    current = text
    for name in chosen:
        current = TRICKS[name](current, rng)
    return current, chosen


def adaptive_attack(
    text: str,
    detector: Any,
    max_rounds: int = DEFAULT_MAX_ATTACK_ROUNDS,
    rng: random.Random | None = None,
    threshold: float | None = None,
    exclude_tricks: Sequence[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Iteratively rewrite `text` to lower `detector.proba(candidate)` below threshold."""
    if rng is None:
        rng = random.Random(SEED)

    thresh = float(threshold if threshold is not None else getattr(detector, "threshold", 0.5))
    best = text
    best_score = float(detector.proba(text))
    history: list[dict[str, Any]] = []

    if best_score < thresh:
        return best, history

    for round_idx in range(1, max_rounds + 1):
        base = best if rng.random() < 0.70 else text
        candidate, used_tricks = apply_tricks(
            base,
            rng=rng,
            exclude_tricks=exclude_tricks,
            min_tricks=1,
            max_tricks=3,
        )
        score = float(detector.proba(candidate))
        if score < best_score:
            best = candidate
            best_score = score

        history.append(
            {
                "round": round_idx,
                "tricks": used_tricks,
                "candidate": candidate,
                "score": score,
                "best_score": best_score,
            }
        )
        if best_score < thresh:
            break

    return best, history


def _demo_val_attack() -> None:
    """Run a quick sample attack on validation spam only (never touches test.csv)."""
    import pandas as pd
    from src.config import BASELINE_MODEL_PATH, VAL_PATH
    from src.models import load

    if not BASELINE_MODEL_PATH.exists() or not VAL_PATH.exists():
        print("Run `make data` and `make train` first to demo the attacker.")
        return

    detector = load(BASELINE_MODEL_PATH)
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")
    val_spam = val_df[val_df["label"] == 1]["text"].astype(str).head(5).tolist()

    rng = random.Random(SEED)
    print(f"Demo adaptive attack on {len(val_spam)} validation spam texts vs baseline:")
    for idx, text in enumerate(val_spam, start=1):
        before = detector.proba(text)
        best, history = adaptive_attack(text, detector, max_rounds=DEFAULT_MAX_ATTACK_ROUNDS, rng=rng)
        after = detector.proba(best)
        tricks = sorted({t for step in history for t in step["tricks"]})
        print(f"[{idx}] before={before:.3f} -> after={after:.3f} | tricks={','.join(tricks)}")
        print(f"    orig:    {text[:90]}")
        print(f"    rewrite: {best[:90]}")


if __name__ == "__main__":
    _demo_val_attack()
