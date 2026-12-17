# ANTIGRAVITY_BUILD.md: build GrinchProof

You are building **GrinchProof**, our entry for HackNorth Problem 1.1 (The Grinch's Spam Letter). Read `REQUIREMENTS.md` first. It is the source of truth. This file says *how* to build it.

Plan before you code. Write `PLAN.md` first, wait for review, then implement.

---

## 0. Kickoff prompt (paste this into Antigravity)

```
Read REQUIREMENTS.md and ANTIGRAVITY_BUILD.md in this repo.
Step 1: write PLAN.md with the task breakdown, file list and risks. Stop and wait for my approval.
Step 2: after approval, implement the tasks. Work on independent tasks in parallel agents where the build guide says so.
Rules: fixed seed 42, never touch the test split until the final evaluation, never train or tune on test data, no real people's messages, write unit tests for the attacker, and keep every result reproducible with `make all`.
After each task, run its tests and show me the output. Do not claim a number you did not compute.
```

---

## 1. Tech stack

- Python 3.11, virtual environment
- `scikit-learn`, `pandas`, `numpy`, `joblib`, `matplotlib`
- `datasets` (Hugging Face) to load `sms_spam`
- `streamlit` for the demo
- `pytest` for tests
- Optional: `transformers` + `torch` only if time allows a small transformer. Char n-grams are enough for the MVP

Keep it CPU-only and fast. Every model should train in under a few minutes.

## 2. Repo structure

```
grinchspamletter/
  README.md
  REQUIREMENTS.md
  ANTIGRAVITY_BUILD.md
  PLAN.md
  TOOLS_AND_AI.md
  Makefile
  requirements.txt
  data/
    raw/                      # downloaded data (git-ignored if large)
    own_scam_texts.csv        # 30+ synthetic scam texts: text,label,lang
    splits/                   # train.csv, val.csv, test.csv (created by script)
  src/
    config.py                 # SEED=42, paths, constants
    data.py                   # load, merge own texts, split 80/10/10 stratified
    normalize.py              # defence: NFKC, strip zero-width, homoglyph map, de-leet
    models.py                 # baseline, char n-gram model, save/load
    attacker.py               # tricks + adaptive loop
    harden.py                 # retrain with attacked train spam
    evaluate.py               # metrics, tables, curves
    explain.py                # one-line "why flagged"
    grinch_log.py             # writes the Grinch log
  app/
    streamlit_app.py          # demo UI
  tests/
    test_attacker.py
    test_split.py
    test_normalize.py
  results/
    metrics_clean_vs_attacked.csv
    metrics_clean_vs_attacked.md
    robustness_curve.png
    grinch_log.csv
  models/                     # saved .joblib files
  notebooks/
    walkthrough.ipynb         # optional
```

## 3. Task breakdown

Run Tasks A and B first (sequential), then C, D and E in parallel, then F, G and H.

### Task A: data and split (`src/data.py`)

1. Load `sms_spam` from Hugging Face. Labels: 0 = ham, 1 = spam.
2. Load `data/own_scam_texts.csv` (columns `text,label,lang`). All rows are label 1.
3. Merge, drop exact duplicates, then make a stratified 80/10/10 split with `random_state=42` on the combined data. Stratify on label.
4. Save `train.csv`, `val.csv`, `test.csv`. Print class counts per split.
5. Write `tests/test_split.py`: no text appears in two splits, ratios are about 80/10/10, seed gives the same split twice.
6. Do not open `test.csv` anywhere except `evaluate.py` in the final step.

### Task B: write the own scam texts (`data/own_scam_texts.csv`)

Write 30+ synthetic scam messages. Mostly English, plus a few in Tamil, Hindi and Telugu (and some Tanglish/Hinglish in English letters). Cover: prize and lottery, fake bank/KYC/OTP, parcel delivery fee, fake job offer, UPI refund, electricity bill disconnection, loan offer. Use fake brand-neutral wording, fake links like `hxxp://prize-claim-now.example`, and no real names, numbers, or accounts. Add a `lang` column (`en`, `ta`, `hi`, `te`, `ta-latn`, `hi-latn`).

### Task C: models (`src/models.py`)

- **Baseline:** `TfidfVectorizer(ngram_range=(1,2), lowercase=True, min_df=2)` + `LogisticRegression(class_weight="balanced", max_iter=1000)`.
- **Stronger:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), min_df=2)` + `LogisticRegression` (or `LinearSVC` with calibration). This is the main robust model.
- Provide `train(model_name, train_df)`, `predict_proba(model, texts)`, `save`, `load`.
- Tune only on `val.csv`. Pick the decision threshold on validation, not test.

### Task D: attacker (`src/attacker.py`)

Implement each trick as a pure function `trick(text, rng) -> str` so it can be tested and combined. Minimum 4, target 7+:

1. `leet_digits`: lookalike swaps (o to 0, l/i to 1, e to 3, a to 4, s to 5), applied to a random subset of characters.
2. `space_inject`: insert spaces or dots inside key words ("f r e e", "w.i.n").
3. `homoglyphs`: replace Latin letters with lookalike Cyrillic/Greek characters.
4. `zero_width`: insert zero-width characters (U+200B, U+200C) inside words.
5. `reword`: replace trigger words using a hand-written synonym map ("free" to "complimentary", "prize" to "reward", "urgent" to "act now", "click" to "tap").
6. `punct_noise`: add odd punctuation or emoji between words, change casing ("fReE pRiZe").
7. `translit_mix`: swap some words for Tanglish/Hinglish equivalents from a small dictionary.

Then the **adaptive loop** (stretch S1):

```
adaptive_attack(text, detector, max_rounds=20, rng):
    best = text; best_score = detector.proba(text)
    for round in 1..max_rounds:
        candidate = apply 1-3 random tricks to best (or to the original text)
        score = detector.proba(candidate)
        if score < best_score: best, best_score = candidate, score
        log (round, trick names, candidate, score)
        if best_score < threshold: break   # slipped through
    return best, history
```

Rules:
- Attack only messages in the split you are working on. For the test report, attack the **test spam** with a fixed attack seed.
- Keep a version of the attacker that supports `exclude_tricks=[...]` for the generalisation check (S3).
- Tests in `tests/test_attacker.py`: each trick changes the text, keeps it non-empty, is deterministic for a given seed, and `homoglyphs`/`zero_width` outputs differ from input at the character level but look similar.

### Task E: normalisation defence (`src/normalize.py`)

`normalize(text)`: Unicode NFKC, remove zero-width characters, map common homoglyphs back to Latin, collapse repeated spaces, de-leet digits inside alphabetic words (careful not to destroy real numbers like prices or OTP codes), lowercase. This is one half of hardening. Keep it switchable so we can report with and without it.

### Task F: hardening (`src/harden.py`)

1. Take **train spam only**, generate attacked versions with the adaptive attacker against the current model.
2. Add the attacked texts (label 1) to the training set. Retrain the char n-gram model, with `normalize` in the pipeline.
3. Optionally repeat for 2 rounds (attack the new model, retrain).
4. Save as `models/hardened.joblib`.
5. Generalisation (S3): train a second hardened model with one trick excluded, then attack with that held-out trick and report recall.

### Task G: evaluation (`src/evaluate.py`)

Run once, at the end, on the untouched test set:

- For each model (baseline, char n-gram, hardened): F1, precision, recall, false-positive rate on ham, on **clean test** and on **attacked test spam**.
- Write `results/metrics_clean_vs_attacked.csv` and `.md` (this is requirement M3/M4).
- Robustness curve (S2): recall vs attack rounds (0 to 20) for the three models, saved as `results/robustness_curve.png`.
- Time per message in ms.
- Write `results/grinch_log.csv` through `grinch_log.py`: columns `id, original, rewrite, tricks, model, score_before, score_after, slipped_through`.
- Print the checklist from `REQUIREMENTS.md` section 10 with the real numbers.

### Task H: explanation (`src/explain.py`) and multilingual (bonus)

- `explain(text, model)`: take the top contributing n-gram features for the spam class from the logistic regression coefficients, and return one sentence, e.g. `Flagged as spam: contains "free prize", an urgent tone, and a suspicious link.` Use simple rules to turn features into phrases (link, money, urgency, prize, OTP/bank). Avoid inventing reasons not in the text.
- Multilingual: add Tamil, Hindi and Telugu rows from the Dravidian dataset or our own texts into train, report scores per language in a separate small table. If the dataset needs a login and is not available, use only our own texts and say so in the README.

### Task I: demo UI (`app/streamlit_app.py`)

Layout, built for a 2 minute live demo:

1. Text box ("Paste or type a text message") and a few example buttons (clean ham, obvious scam, Tanglish scam).
2. Verdict card per model (baseline, hardened): label, spam probability, one-line reason.
3. **"Grinch attack"** button: runs the adaptive attacker against the baseline, shows the rewritten text, the tricks used, and the new scores for both models. Typical story: baseline now says "ham", hardened still says "spam".
4. A "Results" tab: the clean vs attacked table and the robustness curve.
5. Load saved models only (no training in the app). Do not log or store typed text.
6. Handle empty input and very long input gracefully.

Also write `demo_script.md` with the four steps from the deck: input, what happens, result, a failure we handle.

### Task J: docs

- `README.md`: problem, approach, setup (`make setup`, `make all`, `make demo`), results table, robustness curve, honest limits, repo structure.
- `TOOLS_AND_AI.md`: every library, dataset, licence, and the AI tools used (Google Antigravity for scaffolding, Claude for planning and slide drafting), written honestly.
- `Makefile` targets: `setup`, `data`, `train`, `attack`, `harden`, `evaluate`, `demo`, `test`, `all`.

## 4. Guardrails (important)

- **No leakage.** The test split is read only inside `evaluate.py`. The synonym map, homoglyph map and normalisation rules are written by hand, not tuned on test errors.
- **No inflated numbers.** Every number in README or slides must come from a script output saved in `results/`. If a number is missing, write "not run yet".
- **Do not harden by flagging everything.** Always report the false-positive rate on ham next to recall.
- **Explainable code.** Keep modules small and commented. We must be able to explain every component to the judges.
- **Safety.** The attacker is a testing tool for our own synthetic data. No sending, no scraping, no real data.

## 5. Definition of done

1. `make all` runs end to end from a clean clone and produces everything in `results/`.
2. `pytest` passes.
3. Streamlit demo runs offline and the Grinch attack demo works in under 30 seconds.
4. README and `TOOLS_AND_AI.md` are complete and honest.
5. The checklist in `REQUIREMENTS.md` section 10 is filled with real numbers.

## 6. After the build: tell the team

Report back with: the final results table, one failure case that still slips through, anything that did not work, and what you would do next. We use these for slides 7, 8 and 11 of the deck.
