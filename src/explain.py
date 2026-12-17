"""One-line human-readable explanation for GrinchProof spam verdicts (Bonus B2)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.normalize import normalize

CONCEPT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("a suspicious link", ("hxxp://", "http://", "https://", "www.", ".example", ".com/", ".xyz", "bit.ly")),
    ("prize or lottery wording", ("prize", "reward", "won", "winner", "jackpot", "lottery", "draw", "parisu", "inaam", "free", "complimentary")),
    ("money or cash terms", ("cash", "rs", "inr", "rupees", "rooba", "rupaye", "bonus", "refund", "cashback", "$", "₹", "paise", "funds")),
    ("an urgent call to action", ("urgent", "immediately", "right away", "act now", "final warning", "turant", "udane", "expires", "tonight", "within")),
    ("OTP, KYC, or bank verification cues", ("otp", "kyc", "pin", "bank", "account", "debit", "card", "upi", "pan", "blocked", "frozen", "suspended")),
    ("parcel or utility bill pressure", ("parcel", "delivery", "customs", "courier", "package", "electricity", "bill", "disconnected", "power cut")),
    ("job or instant loan bait", ("job", "work from home", "earn", "hiring", "vacancy", "loan", "credit", "interest")),
]


def _top_positive_features(text: str, detector: Any, top_k: int = 5) -> list[str]:
    """Return top positive contributing n-gram strings present in `text`."""
    processed = normalize(text) if getattr(detector, "use_normalize", False) else text
    vec = detector.vectorizer
    clf = detector.classifier

    X = vec.transform([processed])
    if X.nnz == 0:
        return []

    coefs = clf.coef_[0]
    indices = X.indices
    data = X.data
    contributions = data * coefs[indices]

    feature_names = vec.get_feature_names_out()
    ranked = sorted(
        ((float(contrib), str(feature_names[idx]).strip()) for idx, contrib in zip(indices, contributions) if contrib > 0),
        reverse=True,
    )
    seen: set[str] = set()
    top_terms: list[str] = []
    for _, term in ranked:
        clean_term = term.strip()
        if len(clean_term) < 2 or clean_term in seen:
            continue
        seen.add(clean_term)
        top_terms.append(clean_term)
        if len(top_terms) >= top_k:
            break
    return top_terms


def _detect_verified_reasons(text: str) -> list[str]:
    """Match simple rules strictly against observed text (raw + normalized)."""
    raw_lower = text.lower()
    norm_lower = normalize(text)
    combined = f"{raw_lower} {norm_lower}"

    reasons: list[str] = []
    for label, keywords in CONCEPT_RULES:
        if any(kw in combined for kw in keywords):
            reasons.append(label)
        if len(reasons) >= 3:
            break

    # Also check for digits / call-to-action phrasing without inventing unverified claims
    if len(reasons) < 2 and re.search(r"\b(click|tap|reply|call|txt|text)\b", combined):
        reasons.append("a direct call-to-action prompt")

    return reasons


def explain(text: str, detector: Any) -> str:
    """Return a concise one-sentence explanation grounded strictly in `text` and model weights."""
    if not text or not text.strip():
        return "No message text provided."

    prob = float(detector.proba(text))
    thresh = float(getattr(detector, "threshold", 0.5))
    top_terms = _top_positive_features(text, detector, top_k=3)

    if prob < thresh:
        return f"Cleared as ham ({prob:.0%} spam score): few scam cues detected."

    reasons = _detect_verified_reasons(text)
    quoted_terms = [f'"{t}"' for t in top_terms[:2] if len(t) >= 3 and t.isprintable()]

    if reasons and quoted_terms:
        joined_reasons = ", ".join(reasons[:2])
        return f"Flagged as spam: contains {joined_reasons}, with high-weight pattern {quoted_terms[0]}."
    if reasons:
        if len(reasons) == 1:
            return f"Flagged as spam: contains {reasons[0]}."
        return f"Flagged as spam: contains {', '.join(reasons[:-1])}, and {reasons[-1]}."
    if quoted_terms:
        return f"Flagged as spam: matches learned spam character/word patterns ({', '.join(quoted_terms)})."
    return "Flagged as spam: overall message structure matches learned spam patterns."
