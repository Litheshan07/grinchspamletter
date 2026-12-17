# GrinchProof

**HackNorth: Polar Edition — Problem 1.1 ("The Grinch's Spam Letter")**  
**Team Techie Zeekies:** Litheshan K, Lordson B, Mohanapragadeeswar S  
**Track:** AI & ML · **Repo:** https://github.com/Litheshan07/grinchspamletter

GrinchProof is a fast, CPU-only SMS spam and scam detector built to withstand adversarial text obfuscation. We pair a 7-trick adaptive Grinch attacker with a two-part defence—canonical text normalisation plus multi-round adversarial retraining over character n-grams `(2, 5)`—cutting adaptive attack recall drop from **94.20%** (baseline) down to **1.45%** while keeping clean ham false positives at **0.66%**.

---

## Approach

1. **Data & Zero-Leakage Split (`src/data.py`)**
   - Combines the UCI SMS Spam Collection (`ucirvine/sms_spam`, 5,574 rows) with 42 synthetic brand-neutral scam texts (`data/own_scam_texts.csv`) in English, Tamil (`ta`), Hindi (`hi`), Telugu (`te`), Tanglish (`ta-latn`), and Hinglish (`hi-latn`).
   - Deduplicates exact texts to **5,202** rows and creates a deterministic stratified **80 / 10 / 10** split (`SEED = 42`):
     - `train`: 4,161 rows (3,614 ham, 547 spam; 32 own synthetic scams)
     - `val`: 520 rows (452 ham, 68 spam; 4 own synthetic scams)
     - `test`: 521 rows (452 ham, 69 spam; 6 own synthetic scams) — untouched until final evaluation.

2. **Detectors (`src/models.py`)**
   - **Baseline:** `TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2)` + `LogisticRegression(class_weight="balanced")`.
   - **Stronger (`char_ngram`):** `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)` + `LogisticRegression(class_weight="balanced")`.
   - Decision thresholds are tuned strictly on `val.csv` to maximise spam F1 while constraining clean ham FPR (`<= 3%`).

3. **Adaptive Grinch Attacker (`src/attacker.py`)**
   - Seven pure, deterministic tricks: `leet_digits`, `space_inject`, `homoglyphs`, `zero_width`, `reword`, `punct_noise`, and `translit_mix`.
   - `adaptive_attack()` runs up to 20 rounds per spam text, composing 1–3 tricks per round and retaining rewrites that lower the target detector's spam probability below threshold.

4. **Two-Part Hardening (`src/normalize.py`, `src/harden.py`)**
   - **Normalisation:** Strips zero-width characters, maps Cyrillic/Greek homoglyphs back to ASCII Latin, applies Unicode `NFKC`, collapses dotted/spaced words (`w.i.n`, `f r e e`), de-leets digits inside alphabetic words without corrupting OTPs or prices, and lowercases.
   - **Adversarial retraining:** Attacks `train.csv` spam only across 2 rounds (`char_ngram` then `hardened_r1`), merges attacked train spam into the training set, retrains with `normalize()` enabled, and re-tunes the threshold on `val.csv`.

5. **Explainability & Offline Demo (`src/explain.py`, `app/streamlit_app.py`)**
   - Generates a one-line grounded explanation per verdict from positive Logistic Regression n-gram contributions and verified text cues.
   - Runs completely offline from saved `.joblib` pipelines in under 1 ms per message.

---

## Results (Untouched Test Split: 521 messages — 452 ham, 69 spam)

All numbers below come directly from `results/metrics_clean_vs_attacked.csv` and `results/grinch_log.csv` produced by `python -m src.evaluate`:

| Model | Threshold | Clean F1 | Clean Precision | Clean Recall | Clean Ham FPR | Attacked F1 | Attacked Recall | Recall Drop | ms/msg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.53 | 0.9362 | 0.9167 | 0.9565 | 0.0133 | 0.0263 | 0.0145 | 0.9420 | 0.0302 |
| `char_ngram` | 0.37 | 0.9452 | 0.8961 | 1.0000 | 0.0177 | 0.6838 | 0.5797 | 0.4203 | 0.1865 |
| `hardened` | 0.47 | **0.9714** | **0.9577** | 0.9855 | **0.0066** | **0.9640** | **0.9710** | **0.0145** | 0.2199 |

### Robustness Curve (S2)

![GrinchProof Robustness Curve](results/robustness_curve.png)

### Held-Out Trick Generalisation (S3) & Multilingual Check (B1)

- **S3 Generalisation (`reword` held out during hardening, attacked with `reword` only):**  
  Clean Recall = `0.9855` → Attacked Recall = `0.9710` (Recall Drop = `0.0145`, Ham FPR = `0.0066`).
- **Multilingual Test Spam Breakdown (`hardened`):**  
  - `en` (n=65): clean recall `0.9846`, attacked recall `0.9692`  
  - `hi` (n=1), `hi-latn` (n=1), `ta-latn` (n=1), `te` (n=1): `1.0000` clean & attacked recall. *(Note: Tamil script `ta` synthetic rows landed in train/val under the random 80/10/10 split; the IEEE DataPort Dravidian dataset was omitted because it requires an account login.)*

---

## Honest Limits & Failure Cases

1. **Borderline commercial promo pushed below threshold (`id=419`):**  
   `T-Mobile` → `T-Handset` via `punct_noise,reword` moved the hardened spam score from `0.4932` to `0.4604` (just under the `0.47` threshold).
2. **Conversational / adult spam without scam triggers (`id=196`):**  
   Scored `0.3883` cleanly and slipped through without any attack tricks, because it lacks link, money, prize, or KYC/OTP signals.
3. **Small non-English sample size:**  
   Multilingual evaluation relies on our 42 synthetic scams rather than a large external Dravidian corpus.
4. **Next steps:** Add light semantic embeddings (e.g. a quantized MiniLM classifier) as a second-stage check for paraphrased scams, expand regional/code-mixed training data, and include conversational/adult spam patterns.

---

## Setup & Reproducibility

> **Note for Windows:** If GNU `make` is not installed, run the equivalent `.venv\Scripts\python.exe -m ...` commands shown below.

```bash
# 1. Create virtual environment & install dependencies
make setup
# Windows PowerShell equivalent:
# py -3.13 -m venv .venv
# .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run the full reproducible pipeline (data -> train -> harden -> evaluate -> pytest)
make all

# 3. Launch the offline Streamlit demo
make demo
# Windows PowerShell equivalent:
# .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Individual Makefile targets: `setup`, `data`, `train`, `attack`, `harden`, `evaluate`, `demo`, `test`, `all`.

---

## Repository Structure

```text
grinchspamletter/
  README.md
  REQUIREMENTS.md
  ANTIGRAVITY_BUILD.md
  PLAN.md
  TOOLS_AND_AI.md
  demo_script.md
  Makefile
  requirements.txt
  data/
    own_scam_texts.csv        # 42 synthetic multi-language scam texts
    splits/                   # train.csv, val.csv, test.csv (80/10/10 stratified)
  src/
    config.py                 # SEED=42, paths, constants
    data.py                   # load sms_spam + own scams, deduplicate, split
    normalize.py              # NFKC, zero-width strip, homoglyph map, de-leet
    models.py                 # baseline, char_ngram, val threshold tuning, save/load
    attacker.py               # 7 pure tricks + adaptive_attack loop
    harden.py                 # 2-round adversarial retraining + S3 holdout model
    evaluate.py               # final test metrics, S2 curve, S3, Grinch log
    explain.py                # grounded one-line "why flagged" explanation
    grinch_log.py             # writes results/grinch_log.csv
  app/
    streamlit_app.py          # offline demo UI
  tests/
    test_app.py
    test_attacker.py
    test_explain.py
    test_normalize.py
    test_split.py
  models/                     # saved .joblib detectors
  results/
    metrics_clean_vs_attacked.csv
    metrics_clean_vs_attacked.md
    robustness_curve.png
    grinch_log.csv
```

See [TOOLS_AND_AI.md](TOOLS_AND_AI.md) for dataset licences, library inventory, and honest AI-tool attribution.
