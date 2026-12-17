# TOOLS_AND_AI.md

Honest inventory of all libraries, datasets, licences, and AI tools used to build **GrinchProof** (Team Techie Zeekies — HackNorth: Polar Edition, Problem 1.1).

---

## 1. Datasets & Licences

| Asset | Source | Size / Composition | Licence / Usage Notes |
|---|---|---|---|
| **SMS Spam Collection** (`sms_spam`) | UCI Machine Learning Repository via Hugging Face `datasets` (`sms_spam`) | 5,574 English SMS messages (4,827 ham, 747 spam) | CC BY 4.0 (UCI SMS Spam Collection). Used for train/val/test after deduplication. |
| **Synthetic Multilingual Scam Texts** (`data/own_scam_texts.csv`) | Written specifically for this project by the team/AI assistance | 42 synthetic scam texts (`en`, `ta`, `hi`, `te`, `ta-latn`, `hi-latn`), all `label=1` | Original synthetic project data; brand-neutral, `.example` URLs, no real user data. |
| *IEEE DataPort Dravidian Spam SMS* | Not used | — | Gated behind IEEE DataPort account login; omitted so the repo runs cleanly end-to-end offline/publicly without credentials. |

---

## 2. Python Libraries & Tools

| Tool / Library | Purpose | Licence |
|---|---|---|
| **Python 3.13** | Runtime environment (CPU-only) | PSF License |
| **scikit-learn** | `TfidfVectorizer` (word 1–2 n-grams & char `char_wb` 2–5 n-grams), `LogisticRegression`, stratified splitting, metrics | BSD-3-Clause |
| **pandas** & **numpy** | Data loading, deduplication, tabular metric exports | BSD-3-Clause |
| **joblib** | Saving/loading `.joblib` detector pipelines | BSD-3-Clause |
| **matplotlib** | Generating `results/robustness_curve.png` | PSF-based (Matplotlib) |
| **datasets** (Hugging Face) | Loading `sms_spam` | Apache-2.0 |
| **streamlit** | Offline interactive demo UI (`app/streamlit_app.py`) | Apache-2.0 |
| **pytest** | Unit tests for splits, normalisation, and attacker tricks | MIT |

---

## 3. AI Assistants Used (Honest Attribution)

| AI Tool | What It Was Used For |
|---|---|
| **Google Antigravity** (Gemini) | Planning (`PLAN.md`), scaffolding Python modules (`src/*.py`, `tests/*.py`, `app/streamlit_app.py`), drafting synthetic multilingual scam examples (`data/own_scam_texts.csv`), and running/verifying the end-to-end pipeline and tests. |
| **Claude** | Initial requirement structuring, planning review, and pitch deck slide drafting (noted in `ANTIGRAVITY_BUILD.md`). |

All quantitative metrics in `README.md`, `results/`, and `REQUIREMENTS.md` Section 10 are generated directly by `src/evaluate.py` on the held-out `test.csv` split with fixed `SEED = 42`.
