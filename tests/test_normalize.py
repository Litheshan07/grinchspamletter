"""Unit tests for the normalisation defence (Task E)."""

from src.normalize import normalize


def test_strips_zero_width_characters() -> None:
    obfuscated = "Cl\u200bick h\u200cere for your fr\u200dee pri\ufeffze"
    assert normalize(obfuscated) == "click here for your free prize"


def test_maps_cyrillic_and_greek_homoglyphs() -> None:
    # Mix Cyrillic а, е, о, р, с and Greek ο, α
    obfuscated = "Fr\u0435\u0435 \u0440riz\u0435 f\u03bfr y\u043eu c\u0430ll n\u043ew"
    assert normalize(obfuscated) == "free prize for you call now"


def test_collapses_spaced_and_dotted_words() -> None:
    assert normalize("w.i.n your f r e e gift") == "win your free gift"
    assert normalize("f.r.3.3 c a s h") == "free cash"


def test_deleets_words_without_corrupting_otps_or_prices() -> None:
    text = "Your 0TP is 482910 and bill is $500 for fr33 pr1z3"
    norm = normalize(text)
    assert "482910" in norm
    assert "$500" in norm
    assert "free prize" in norm
    assert "otp" in norm


def test_normalize_is_idempotent_and_handles_empty() -> None:
    assert normalize("") == ""
    sample = "URG3NT: c l i c k hxxp://test.example for $1000"
    once = normalize(sample)
    twice = normalize(once)
    assert once == twice
