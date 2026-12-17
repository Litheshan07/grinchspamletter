"""Unit tests for the adversarial attacker (Task D)."""

import random

from src.attacker import TRICKS, adaptive_attack, apply_tricks, homoglyphs, zero_width
from src.normalize import normalize

SAMPLE = "URGENT! Claim your free cash prize now. Click here to verify your bank account."


class _DummyDetector:
    """Simple keyword-counting detector for unit testing adaptive_attack."""

    threshold = 0.5

    def proba(self, text: str) -> float:
        triggers = ("urgent", "free", "prize", "click", "cash", "verify", "bank", "account")
        lowered = text.lower()
        hits = sum(1 for t in triggers if t in lowered)
        return min(0.99, 0.1 + 0.11 * hits)


def test_every_trick_mutates_is_nonempty_and_deterministic() -> None:
    for name, fn in TRICKS.items():
        out1 = fn(SAMPLE, random.Random(42))
        out2 = fn(SAMPLE, random.Random(42))
        assert isinstance(out1, str) and len(out1.strip()) > 0, f"{name} returned empty"
        assert out1 == out2, f"{name} was not deterministic for fixed seed"
        assert out1 != SAMPLE, f"{name} did not mutate sample text"


def test_homoglyphs_and_zero_width_differ_at_codepoint_level_but_normalize_back() -> None:
    h_out = homoglyphs(SAMPLE, random.Random(42))
    assert h_out != SAMPLE
    assert any(ord(ch) > 127 for ch in h_out)
    assert normalize(h_out) == normalize(SAMPLE)

    z_out = zero_width(SAMPLE, random.Random(42))
    assert z_out != SAMPLE
    assert ("\u200b" in z_out) or ("\u200c" in z_out)
    assert normalize(z_out) == normalize(SAMPLE)


def test_exclude_tricks_omits_heldout_trick() -> None:
    rng = random.Random(7)
    for _ in range(25):
        _, chosen = apply_tricks(SAMPLE, rng, exclude_tricks=["reword", "homoglyphs"])
        assert "reword" not in chosen
        assert "homoglyphs" not in chosen


def test_adaptive_attack_reduces_score_and_logs_history() -> None:
    detector = _DummyDetector()
    start_score = detector.proba(SAMPLE)
    best, history = adaptive_attack(SAMPLE, detector, max_rounds=15, rng=random.Random(42))
    end_score = detector.proba(best)

    assert len(history) >= 1
    assert end_score <= start_score
    assert "round" in history[0] and "tricks" in history[0] and "score" in history[0]
