# REQUIREMENTS.md: GrinchProof (HackNorth: Polar Edition, Problem 1.1)

Give this file to Antigravity together with `ANTIGRAVITY_BUILD.md`. It is the source of truth for what must be built.

- Team: Techie Zeekies (Litheshan K, Lordson B, Mohanapragadeeswar S)
- Track: AI & ML
- Problem: 1.1 The Grinch's Spam Letter: scam texts that dodge your filter
- Event: 17-18 Dec 2026, VIT Chennai
- Repo: https://github.com/Litheshan07/grinchspamletter

---

## 1. The problem (from the organisers)

**Scenario:** "I will send Whoville a thousand fake 'you won a prize' texts. Then I will reword each one until your filter lets it through."

**Mission:** Build an SMS spam and scam detector. Write a small attacker that rewrites spam to fool it (swapping letters for lookalike digits, adding spaces, rewording). Measure how much the detector drops, and harden it until the drop is small.

## 2. Must-have (MVP). All four are mandatory

| ID | Requirement | Done when |
|----|-------------|-----------|
| M1 | A baseline detector (TF-IDF + logistic regression) AND a stronger one (character n-grams or a small transformer) | Both trained, both scored on the clean test set |
| M2 | An attacker with at least 4 rewrite tricks | 4+ distinct tricks implemented and unit-tested |
| M3 | A table comparing detector scores on clean test messages vs attacked test messages | Table saved as CSV and Markdown, shown in README |
| M4 | A hardened detector with its new score on attacked messages | Hardened model scored on attacked test set, drop reported |

## 3. Bonus (do after the MVP works)

| ID | Requirement |
|----|-------------|
| B1 | Messages in other languages (Tamil, Hindi, Telugu etc.) |
| B2 | A one-line explanation of why a text was flagged |

## 4. Our stretch goals (to stand out)

| ID | Goal |
|----|------|
| S1 | Adaptive attacker: keeps trying rewrites until the detector says "ham" or a round limit is hit |
| S2 | Robustness curve: recall vs number of attack rounds for baseline, char n-gram and hardened models |
| S3 | Generalisation check: hold out one attack trick from hardening, then attack with it, to show the hardened model is not just memorising |
| S4 | Tanglish and Hinglish (Tamil/Hindi written in English letters) scam texts |
| S5 | Polished Streamlit demo UI |

## 5. Data and tools

| Item | Detail |
|------|--------|
| Main dataset | SMS Spam Collection (UCI): 5,574 English messages, 4,827 ham, 747 spam. Hugging Face name: `sms_spam` |
| Own scam texts | 30+ self-written scam texts, mostly English plus a few in Tamil, Hindi, Telugu etc. Never use real people's messages |
| Bonus data | Spam SMS in Dravidian Languages (about 7,700 messages, English, Tamil, Telugu, Kannada, Malayalam). IEEE DataPort, DOI 10.21227/dcym-pd69. Free account may be needed. Check its licence |
| Split | 80/10/10 train/validation/test with a fixed seed (42). Keep the 10% test set untouched until the very end |
| Language | English is the main language. Other languages are listed as (Tamil, Hindi, Telugu etc.) and are an add-on |

## 6. Metric and baseline

- Primary metric: **F1 on the spam class**, plus **recall on attacked spam**.
- Baseline to beat: our own TF-IDF + logistic regression model.
- Report: the **drop in recall under attack**, before and after hardening.
- Also report precision and the false-positive rate on ham, so we can show we did not harden by flagging everything.

## 7. Deliverables (what judges receive)

1. A notebook or repo (public GitHub repo with a README).
2. The **Grinch log**: a file that records every attack tried, the rewrite, the detector score before and after, and whether it slipped through.
3. A **5-minute live demo** where a judge types a scam text.
4. A one-page summary.
5. A tools and AI list (which AI tools we used and for what, with licences of models and datasets).
6. A pitch deck, max 12 slides (already prepared: `TechieZeekies_GrinchProof_HackNorth.pptx`).

## 8. Judging cues (from the organisers' template)

- Real numbers and real failures score higher than a perfect claim. Show one failure case and what we would do next.
- Be honest about AI tools used. It counts in our favour.
- Show who built which part, and be able to explain every component.
- Keep the demo under 2 minutes inside the pitch. Record a backup video.

## 9. Rules and constraints

- Use only public data and our own synthetic scam texts. No real people's messages. No real phone numbers, names, or bank details.
- The attacker only rewrites our own synthetic or dataset spam, for testing the filter. Do not build a tool that sends texts or writes new scams aimed at real people.
- No test-set leakage: the attacker, the hardening step and any normalisation rules must be fit or tuned using train/validation data only.
- Fixed seeds everywhere so results can be reproduced.
- The demo must not store the text a user types.

## 10. Numbers the deck needs from the final run

Fill these into slide 8 and the README:

- [x] F1 (spam) on clean test: baseline 0.9362 , char n-gram 0.9452 , hardened 0.9714
- [x] Recall (spam) on attacked test: baseline 0.0145 , char n-gram 0.5797 , hardened 0.9710
- [x] Drop in recall under attack: before hardening 0.9420 (char n-gram 0.4203) , after hardening 0.0145
- [x] False-positive rate on ham (clean test): baseline 0.0133 , char n-gram 0.0177 , hardened 0.0066
- [x] Time per message (ms): baseline 0.0302 , char n-gram 0.1865 , hardened 0.2199
- [x] Test set size: 521 (452 ham, 69 spam)
- [x] One failure example that still slips through: id=419 (`punct_noise,reword` dropped score 0.4932 -> 0.4604, below 0.47 threshold: `Block Breaker now comes in deluxe format with new features and great graphics from T-Handset. Buy for just £5 by replying GET BBDELUXE and take the challenge`); plus clean miss id=196 (score 0.3883, adult/dating spam lacking scam triggers)

## 11. Acceptance checklist

- [x] M1 to M4 done and reproducible with one command
- [x] Test set never used for training, tuning or attacker design
- [x] Grinch log generated
- [x] README has setup steps, results table, robustness curve, limits
- [ ] Demo runs offline from saved models, with a recorded backup video
- [x] `TOOLS_AND_AI.md` lists tools, datasets, licences and AI assistants honestly
