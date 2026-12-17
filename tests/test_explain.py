"""Unit tests for one-line spam explanations (Bonus B2)."""

import pandas as pd

from src.explain import explain
from src.models import train


def test_explain_grounds_reasons_in_text() -> None:
    df = pd.DataFrame(
        [
            {"text": "URGENT! Claim your free cash prize now at hxxp://prize.example", "label": 1},
            {"text": "Win free cash reward today! Click hxxp://win-now.example", "label": 1},
            {"text": "Your bank KYC is blocked, verify OTP immediately at hxxp://bank.example", "label": 1},
            {"text": "Hey, are we meeting at 5pm for coffee?", "label": 0},
            {"text": "Don't forget to bring the project notes tomorrow.", "label": 0},
            {"text": "See you after class near the library.", "label": 0},
        ]
    )
    model = train("char_ngram", df, use_normalize=True, seed=42)
    spam_msg = "URGENT! You won a free cash prize, click hxxp://prize.example"
    ham_msg = "Hey, see you near the library at 5pm."

    spam_reason = explain(spam_msg, model)
    ham_reason = explain(ham_msg, model)

    assert "Flagged as spam" in spam_reason
    assert "suspicious link" in spam_reason or "prize" in spam_reason
    assert "Cleared as ham" in ham_reason
    assert explain("", model) == "No message text provided."
