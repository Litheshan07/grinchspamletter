"""Normalisation defence for GrinchProof.

Reverses common adversarial obfuscations (zero-width chars, homoglyphs,
compatibility Unicode, spaced-out letters, and leetspeak digits inside words)
without corrupting genuine numbers such as prices or OTP codes.
"""

from __future__ import annotations

import re
import unicodedata

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")

# Hand-written mapping from common Cyrillic and Greek lookalikes to ASCII Latin.
HOMOGLYPH_TO_LATIN: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0455": "s",  # ѕ
    "\u04bb": "h",  # һ
    "\u0501": "d",  # ԁ
    "\u051b": "q",  # ԛ
    "\u051d": "w",  # ԝ
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0405": "S",  # Ѕ
    # Greek lowercase & uppercase lookalikes
    "\u03b1": "a",  # α
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c4": "t",  # τ
    "\u03c7": "x",  # χ
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a7": "X",  # Χ
}
HOMOGLYPH_TRANS = str.maketrans(HOMOGLYPH_TO_LATIN)

LEET_MAP: dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

# Spaced single characters like "f r e e" or "w i n" (at least 3 chars, whitespace-bounded)
SPACED_WORD_RE = re.compile(r"(?:^|(?<=\s))(?:[A-Za-z0-9@\$]\s+){2,}[A-Za-z0-9@\$](?=\s|$)")
# Dot-separated single characters like "w.i.n" or "f.r.e.e" (at least 3 chars)
DOTTED_WORD_RE = re.compile(r"(?<![\w.])(?:[A-Za-z0-9@\$]\.){2,}[A-Za-z0-9@\$](?![\w.])")
# ID-like tokens with 1-3 leading letters + 3+ trailing digits (e.g. PK88412, WIN420)
ALNUM_CODE_RE = re.compile(r"^[A-Za-z]{1,3}\d{3,}$")
URL_OR_DOMAIN_RE = re.compile(r"(?:https?|hxxps?)://\S+", re.IGNORECASE)


def _collapse_spaced_match(match: re.Match[str]) -> str:
    span = match.group(0)
    compact = re.sub(r"\s+", "", span)
    # Only collapse if there are at least 2 letters (avoid collapsing "1 2 3")
    if sum(ch.isalpha() for ch in compact) >= 2:
        return compact
    return span


def _collapse_dotted_match(match: re.Match[str]) -> str:
    span = match.group(0)
    compact = span.replace(".", "")
    if sum(ch.isalpha() for ch in compact) >= 2:
        return compact
    return span


def _deleet_token(token: str) -> str:
    # Preserve URLs untouched beyond NFKC/homoglyphs
    if "://" in token:
        return token
    # Strip outer punctuation while preserving inner characters
    m = re.match(r"^([^A-Za-z0-9@\$]*)(.+?)([^A-Za-z0-9@\$]*)$", token)
    if not m:
        return token
    prefix, core, suffix = m.groups()
    # Must contain at least one ASCII letter to be treated as a word (protects pure numbers like 482910 or $500)
    if not any("a" <= ch.lower() <= "z" for ch in core):
        return token
    # Preserve alphanumeric codes like PK88412 or WIN420
    if ALNUM_CODE_RE.match(core):
        return token

    de_leeted = "".join(LEET_MAP.get(ch, ch) for ch in core)
    return f"{prefix}{de_leeted}{suffix}"


def normalize(text: str) -> str:
    """Normalize obfuscated text back toward clean canonical form."""
    if not text:
        return ""

    # 1. Strip zero-width / invisible characters
    cleaned = ZERO_WIDTH_RE.sub("", str(text))

    # 2. Map common homoglyphs to Latin ASCII
    cleaned = cleaned.translate(HOMOGLYPH_TRANS)

    # 3. Unicode NFKC normalization
    cleaned = unicodedata.normalize("NFKC", cleaned)

    # 4. Collapse obfuscated dotted/spaced words ("w.i.n", "f r e e")
    cleaned = DOTTED_WORD_RE.sub(_collapse_dotted_match, cleaned)
    cleaned = SPACED_WORD_RE.sub(_collapse_spaced_match, cleaned)

    # 5. De-leet tokens that mix letters and lookalike digits
    tokens = cleaned.split()
    tokens = [_deleet_token(tok) for tok in tokens]
    cleaned = " ".join(tokens)

    # 6. Collapse repeated whitespace and lowercase
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned
