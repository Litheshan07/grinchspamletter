# PLAN.md — GrinchProof (HackNorth: Polar Edition, Problem 1.1)

This plan translates `REQUIREMENTS.md` and `ANTIGRAVITY_BUILD.md` into an actionable implementation plan for **GrinchProof**. Once approved, we will execute Tasks A–J following all guardrails (fixed `SEED = 42`, zero test-set leakage, synthetic-only scam texts, CPU-only fast execution, and full reproducibility).

---

## 1. Non-Negotiable Guardrails
1. **No test-set leakage:** `data/splits/test.csv` is created once in `src/data.py` and read **only** in `src/evaluate.py` (plus non-content overlap assertions in `tests/test_split.py`). Hyperparameters, decision thresholds, hand-written synonym/homoglyph/de-leet maps, and adversarial hardening data use `train.csv` and `val.csv` only.
2. **Determinism:** `SEED = 42` across splits, scikit-learn models, and attacker RNGs.
3. **Balanced hardening:** Always report **false-positive rate (FPR) on clean ham** alongside spam recall and F1 so we prove we did not harden by over-flagging ham.
4. **Safety & privacy:** Synthetic scam messages only (brand-neutral, `.example` URLs, fake numbers). The Streamlit demo never logs or persists user input.
5. **Honest reporting:** Every metric in `README.md`, `REQUIREMENTS.md` Section 10, and the team handoff comes directly from `src/evaluate.py` outputs in `results/`.

---

## 2. Execution Plan & Task Breakdown

### Phase 1 — Data & Synthetic Scams (Sequential: A → B, then run data split)
- **Task B (`data/own_scam_texts.csv`)** *(written before running `src/data.py` so the split merges both sources)*:
  - Author **36+ synthetic scam messages** (`text,label,lang`, all `label = 1`).
  - Languages: mostly `en`, plus `ta` (Tamil), `hi` (Hindi), `te` (Telugu), `ta-latn` (Tanglish), and `hi-latn` (Hinglish).
  - Categories covered: prize/lottery, fake bank/KYC/OTP, parcel delivery fee, fake job offer, UPI refund, electricity bill disconnection, and loan offer.
  - Brand-neutral wording, fake domains (`hxxp://prize-claim-now.example`, etc.), zero real phone numbers/accounts/names.
- **Task A (`src/config.py`, `src/data.py`, `tests/test_split.py`)**:
  - `src/config.py`: Centralize `SEED = 42`, directory/file paths, split ratios (`0.8 / 0.1 / 0.1`), and default model/attack settings.
  - `src/data.py`: Load `sms_spam` from Hugging Face `datasets` (`0 = ham`, `1 = spam`), load `data/own_scam_texts.csv`, merge with a `lang` column (default `"en"` for `sms_spam`) and `source` column (`"sms_spam"` / `"own"`), drop exact duplicate `text` rows, perform stratified 80/10/10 split (`train.csv`, `val.csv`, `test.csv`) with `random_state = 42`, and print per-split class counts.
  - `tests/test_split.py`: Assert zero text overlap across `train`/`val`/`test`, approximate 80/10/10 ratios, and identical splits across repeated runs with `SEED = 42`.

### Phase 2 — Core Models, Attacker & Normaliser (Parallel: C, D, E)
- **Task C (`src/models.py`)**:
  - **Baseline (`baseline`)**: `TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2)` + `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`.
  - **Char n-gram (`char_ngram`)**: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)` + `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`.
  - Support optional text preprocessing (`normalize` callable) inside a clean wrapper/pipeline so models stay self-contained when saved/loaded.
  - Expose `train(model_name, train_df, val_df=None, use_normalize=False)`, `predict_proba(model, texts)`, `predict(model, texts)`, `tune_threshold(model, val_df)`, `save(model, path)`, and `load(path)`.
  - Tune the decision threshold on `val.csv` only (maximising spam F1 subject to keeping ham FPR low).
- **Task D (`src/attacker.py`, `tests/test_attacker.py`)**:
  - Implement 7 pure trick functions `trick(text, rng) -> str`:
    1. `leet_digits`: random subset swap (`o->0`, `l/i->1`, `e->3`, `a->4`, `s->5`).
    2. `space_inject`: insert spaces or dots inside key/alphabetic words (e.g., `"f r e e"`, `"w.i.n"`).
    3. `homoglyphs`: swap subset of Latin characters for visually similar Cyrillic/Greek lookalikes.
    4. `zero_width`: inject `\u200b` / `\u200c` inside words.
    5. `reword`: hand-crafted trigger-word synonym replacements (`free`→`complimentary`, `prize`→`reward`, `urgent`→`act now`, `click`→`tap`, etc.).
    6. `punct_noise`: random casing jitter (`fReE pRiZe`) + odd punctuation/emoji separators.
    7. `translit_mix`: swap trigger words with Tanglish/Hinglish equivalents from a small hand-written dictionary.
  - Support `exclude_tricks=[...]` for the S3 generalisation check.
  - Implement `adaptive_attack(text, detector, max_rounds=20, rng=..., threshold=None, exclude_tricks=None) -> tuple[str, list[dict]]`: iteratively tries 1–3 random tricks on `best` or original `text`, keeps rewrites that lower `detector.proba(candidate)`, logs `(round, tricks, candidate, score)`, and stops early if `best_score < threshold`.
  - `tests/test_attacker.py`: Verify each trick mutates relevant inputs, returns non-empty strings, is deterministic for a fixed `random.Random(seed)`, `homoglyphs` and `zero_width` differ at codepoint level while normalizing back cleanly, `exclude_tricks` omits excluded tricks, and `adaptive_attack` logs history and reduces or maintains score.
- **Task E (`src/normalize.py`, `tests/test_normalize.py`)**:
  - Implement `normalize(text: str) -> str`:
    1. Strip zero-width / invisible characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`).
    2. Map common Cyrillic/Greek homoglyphs back to Latin equivalents.
    3. Apply Unicode `NFKC` normalization.
    4. Safely de-leet digits inside alphabetic contexts (e.g., `fr33`, `w1n`, `c4sh`, `0ffer`) while preserving standalone numbers like prices, OTPs, or phone-like digit blocks.
    5. Collapse spaced-out single letters (e.g., `f r e e` / `w.i.n` patterns) carefully and normalize whitespace + lowercase.
  - `tests/test_normalize.py`: Verify zero-width removal, homoglyph restoration, de-leeting without corrupting `"OTP 482910"` or `"Rs 500"`, and idempotency.

### Phase 3 — Hardening, Evaluation & Explainability (F → G, H in parallel)
- **Task F (`src/harden.py`)**:
  - Load `train.csv` and `val.csv` (never `test.csv`).
  - Take **train spam only**, run `adaptive_attack` against the current `char_ngram` model (optionally 2 rounds: attack initial `char_ngram`, retrain with `normalize=True`, then attack the round-1 model on train spam and retrain) with a fixed seed (`SEED = 42`).
  - Combine clean `train.csv` + attacked train spam (`label = 1`), train the `char_ngram` model with `normalize` enabled, tune threshold on `val.csv`, and save `models/hardened.joblib`.
  - **S3 Generalisation check:** Train a second hardened model `models/hardened_holdout.joblib` excluding one trick (e.g., `homoglyphs` or `reword` — specifically a trick not trivially inverted by `normalize`, such as `reword`, or test `reword` / `punct_noise` / `space_inject`) so we genuinely test generalisation beyond memorization.
- **Task G (`src/grinch_log.py`, `src/evaluate.py`)**:
  - `src/grinch_log.py`: Helper to format and write `results/grinch_log.csv` with exact columns: `id, original, rewrite, tricks, model, score_before, score_after, slipped_through`.
  - `src/evaluate.py` (single final run on untouched `data/splits/test.csv`):
    - Evaluate `baseline`, `char_ngram`, and `hardened` on **clean test** and **attacked test spam** (attacked with `adaptive_attack`, fixed seed).
    - Compute spam **F1**, **precision**, **recall**, **ham FPR**, **drop in recall under attack**, and **inference latency (ms/message)**.
    - Write `results/metrics_clean_vs_attacked.csv` and `results/metrics_clean_vs_attacked.md`.
    - Compute **robustness curve (S2)** across attack rounds `0..20` for all 3 models and save `results/robustness_curve.png`.
    - Run **S3 generalisation check** (`hardened_holdout` attacked exclusively with the held-out trick) and **B1 multilingual breakdown** (metrics by `lang` where test samples exist).
    - Write `results/grinch_log.csv` and print the filled `REQUIREMENTS.md` Section 10 checklist + one concrete failure example that slipped through.
- **Task H (`src/explain.py`)**:
  - `explain(text, model)`: Inspect top positive spam n-gram features from the model's `TfidfVectorizer` + `LogisticRegression` coefficients present in the input (normalized if the model uses normalization).
  - Map active features and observed patterns via transparent rules into one concise human-readable sentence (e.g., `Flagged as spam: contains "free prize", an urgent tone, and a suspicious link.`), never inventing triggers absent from the text.

### Phase 4 — Demo UI & Documentation (I → J)
- **Task I (`app/streamlit_app.py`, `demo_script.md`)**:
  - Offline Streamlit UI loading `models/baseline.joblib` and `models/hardened.joblib` only (no training, no logging/saving typed messages).
  - Handles empty and oversized inputs gracefully.
  - Message input box + quick example buttons (clean ham, obvious scam, Tanglish scam).
  - Side-by-side verdict cards (Baseline vs Hardened): predicted label, spam probability, and one-line `explain()` reason.
  - **"Grinch attack"** button: runs `adaptive_attack` against `baseline` (capped cleanly so it finishes in <5–10s), displays the rewritten text, tricks applied, and updated verdicts/scores for both Baseline and Hardened.
  - **"Results"** tab: renders `results/metrics_clean_vs_attacked.csv` and `results/robustness_curve.png`.
  - Write `demo_script.md` covering the 4 pitch-demo steps (input, what happens, result, a failure we handle).
- **Task J (`README.md`, `TOOLS_AND_AI.md`, `Makefile`, `requirements.txt`)**:
  - `requirements.txt` & `Makefile` targets: `setup`, `data`, `train`, `attack`, `harden`, `evaluate`, `demo`, `test`, `all` (plus a cross-platform `run_all.py` helper if needed on Windows where GNU `make` may not be installed, while keeping `Makefile` clean and standard).
  - `README.md`: problem summary, approach, setup/run commands, generated results table, embedded `results/robustness_curve.png`, honest limitations/failure case, and repo layout.
  - `TOOLS_AND_AI.md`: complete inventory of libraries, datasets, licences, and honest AI-tool attribution.

---

## 3. Complete File List

```text
f:\the grinch spam letter\
  README.md
  REQUIREMENTS.md            (existing)
  ANTIGRAVITY_BUILD.md       (existing)
  PLAN.md                    (this file)
  TOOLS_AND_AI.md
  demo_script.md
  Makefile
  requirements.txt
  data/
    own_scam_texts.csv
    splits/
      train.csv              (generated)
      val.csv                (generated)
      test.csv               (generated)
  src/
    __init__.py
    config.py
    data.py
    normalize.py
    models.py
    attacker.py
    harden.py
    evaluate.py
    explain.py
    grinch_log.py
  app/
    streamlit_app.py
  tests/
    test_split.py
    test_attacker.py
    test_normalize.py
  models/
    baseline.joblib          (generated)
    char_ngram.joblib        (generated)
    hardened.joblib          (generated)
    hardened_holdout.joblib  (generated)
  results/
    metrics_clean_vs_attacked.csv   (generated)
    metrics_clean_vs_attacked.md    (generated)
    robustness_curve.png            (generated)
    grinch_log.csv                  (generated)
```

---

## 4. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Windows environment lacks GNU `make` and has Python 3.13/3.14 (vs 3.11 in spec)** | `make all` may not run natively in PowerShell without `make`; some packages (e.g., older `pyarrow` inside `datasets`) might need Python 3.13 or fallback download. | Use a `.venv` (testing Python 3.13 if 3.14 lacks prebuilt wheels for `datasets`/`streamlit`), write a clean standard `Makefile`, and verify every step runs cleanly in PowerShell (and via `make` if available). |
| **Over-aggressive `normalize()` hurts clean ham (high FPR)** | De-leeting or dot/space collapsing could mangle legitimate codes, prices, or abbreviations. | Restrict de-leeting to tokens containing letters (`[a-zA-Z]`), preserve pure numeric strings (`482910`, `500`), only collapse single-letter spaced sequences (`\b([a-zA-Z]\s+){2,}[a-zA-Z]\b`), and verify with `test_normalize.py` + ham FPR reporting. |
| **Adaptive attack runtime during hardening/evaluation** | Running 20 rounds on hundreds of spam texts sequentially could take too long. | Vectorizer + LogisticRegression inference takes sub-millisecond per message; we will measure latency and ensure `harden.py` and `evaluate.py` complete in well under 1–2 minutes on CPU. |
| **Threshold tuning leakage or overfitting to attacked texts** | Hardened model might memorize specific tricks or flag everything as spam. | Tune thresholds solely on `val.csv` (balancing spam F1 and ham FPR), run the S3 held-out trick test (`reword` held out), and report clean ham FPR on every model. |
| **Dravidian dataset gated behind IEEE DataPort login** | Cannot download automatically without credentials. | Use our synthetic multilingual (`ta`, `hi`, `te`, `ta-latn`, `hi-latn`) texts in `data/own_scam_texts.csv` and document honestly in `README.md` and `TOOLS_AND_AI.md` if IEEE DataPort is not used. |

---

*Ready for your review and approval before starting Phase 1 implementation.*
