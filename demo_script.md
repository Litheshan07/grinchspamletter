# GrinchProof Live Demo Script (< 2 Minutes)

This script walks through the four steps shown in the pitch deck using the offline Streamlit app (`streamlit run app/streamlit_app.py`).

## 1. Input
- Click **"Example: Obvious scam"** (or paste any judge-provided synthetic scam message into the text box).
- Notice the baseline word TF-IDF detector and the hardened detector both score it cleanly as **SPAM** with a one-line explanation citing prize wording and the suspicious link.
- Also click **"Example: Clean ham"** briefly to show that normal messages stay **HAM** (low false-positive rate).

## 2. What Happens ("Grinch attack")
- Switch back to **"Example: Obvious scam"** and click the **"Grinch attack"** button.
- The adaptive attacker runs up to 20 rounds against the baseline detector, combining tricks such as leetspeak (`o -> 0`, `e -> 3`), space/dot injection (`f.r.e.e`), Cyrillic homoglyphs, zero-width characters, and synonym rewording until the baseline score drops below its threshold.

## 3. Result
- Look at the two **"After Attack"** verdict cards side by side:
  - **Baseline After Attack** flips to **HAM** (the Grinch's obfuscated scam slipped through).
  - **Hardened After Attack** normalizes the invisible characters, homoglyphs, spacing, and leetspeak, uses character n-grams `(2,5)`, and stays **SPAM**.
- Click the **"Results"** tab to show the clean vs. attacked test table and the 20-round robustness curve.

## 4. A Failure We Handle (and One Honest Limit)
- **What we handle:** Click **"Example: Tanglish scam"** (`Ungalukku 50000 rooba lottery prize...`) — even code-mixed Tanglish/Hinglish scams are flagged by the hardened model because it includes synthetic multilingual scams in training.
- **Honest limit:** Pure semantic paraphrasing that replaces every classic scam keyword with polite, indirect phrasing (or unseen regional slang with zero overlap) can still lower confidence and occasionally slip through — which we show directly in our evaluation failure example and address in our next steps.
