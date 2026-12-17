"""Final evaluation script on the untouched test split (Task G).

Evaluates baseline, char_ngram, and hardened models on clean and attacked
test data, writes CSV/Markdown tables, plots the S2 robustness curve, saves
`results/grinch_log.csv`, runs S3 held-out trick generalisation and B1
multilingual breakdown, and prints the REQUIREMENTS.md Section 10 checklist.
"""

from __future__ import annotations

import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.attacker import TRICKS, adaptive_attack
from src.config import (
    BASELINE_MODEL_PATH,
    CHAR_NGRAM_MODEL_PATH,
    DEFAULT_MAX_ATTACK_ROUNDS,
    GRINCH_LOG_PATH,
    HARDENED_HOLDOUT_MODEL_PATH,
    HARDENED_MODEL_PATH,
    HOLDOUT_TRICK,
    METRICS_CSV_PATH,
    METRICS_MD_PATH,
    RESULTS_DIR,
    ROBUSTNESS_CURVE_PATH,
    SEED,
    TEST_PATH,
)
from src.grinch_log import write_grinch_log
from src.models import SpamDetector, load


def _compute_metrics(y_true: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    prec = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    tn, fp, _, _ = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "ham_fpr": fpr}


def _measure_ms_per_msg(model: SpamDetector, texts: list[str], repeats: int = 3) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        _ = model.predict(texts)
    elapsed = time.perf_counter() - start
    return (elapsed / (len(texts) * repeats)) * 1000.0


def _evaluate_model_clean_and_attacked(
    model_key: str,
    model: SpamDetector,
    test_df: pd.DataFrame,
    max_rounds: int = DEFAULT_MAX_ATTACK_ROUNDS,
    exclude_tricks: list[str] | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["label"].astype(int).to_numpy()
    langs = test_df["lang"].astype(str).tolist() if "lang" in test_df.columns else ["en"] * len(texts)

    # Clean test evaluation + latency
    clean_preds = model.predict(texts)
    clean_metrics = _compute_metrics(y_true, clean_preds)
    ms_per_msg = _measure_ms_per_msg(model, texts)

    # Adaptive attack on test spam only
    rng = random.Random(seed)
    attacked_texts = list(texts)
    spam_indices = [i for i, lbl in enumerate(y_true) if lbl == 1]

    round_evaded_counts = np.zeros(max_rounds + 1, dtype=int)
    log_records: list[dict[str, Any]] = []
    attacked_spam_langs: list[tuple[str, bool, bool]] = []

    for spam_idx in spam_indices:
        orig = texts[spam_idx]
        score_before = float(model.proba(orig))
        clean_caught = score_before >= model.threshold

        best, history = adaptive_attack(
            orig,
            model,
            max_rounds=max_rounds,
            rng=rng,
            exclude_tricks=exclude_tricks,
        )
        score_after = float(model.proba(best))
        slipped = score_after < model.threshold
        attacked_texts[spam_idx] = best

        # Track cumulative evasions by round r in 0..max_rounds for robustness curve (S2)
        evasion_round = None
        if not clean_caught:
            evasion_round = 0
        else:
            for step in history:
                if step["best_score"] < model.threshold:
                    evasion_round = int(step["round"])
                    break
        if evasion_round is not None:
            round_evaded_counts[evasion_round:] += 1

        tricks_used = sorted({t for step in history for t in step["tricks"]})
        log_records.append(
            {
                "id": int(spam_idx),
                "original": orig,
                "rewrite": best,
                "tricks": ",".join(tricks_used) if tricks_used else "none",
                "model": model_key,
                "score_before": round(score_before, 4),
                "score_after": round(score_after, 4),
                "slipped_through": bool(slipped),
            }
        )
        attacked_spam_langs.append((langs[spam_idx], clean_caught, not slipped))

    attacked_preds = model.predict(attacked_texts)
    attacked_metrics = _compute_metrics(y_true, attacked_preds)

    n_spam = len(spam_indices)
    recall_curve = [float((n_spam - round_evaded_counts[r]) / n_spam) if n_spam > 0 else 0.0 for r in range(max_rounds + 1)]

    return {
        "model": model_key,
        "threshold": float(model.threshold),
        "use_normalize": bool(model.use_normalize),
        "clean": clean_metrics,
        "attacked": attacked_metrics,
        "recall_drop": clean_metrics["recall"] - attacked_metrics["recall"],
        "ms_per_msg": ms_per_msg,
        "recall_curve": recall_curve,
        "log_records": log_records,
        "spam_lang_outcomes": attacked_spam_langs,
    }


def _plot_robustness_curve(results_by_model: list[dict[str, Any]], out_path=ROBUSTNESS_CURVE_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = list(range(len(results_by_model[0]["recall_curve"])))

    styles = {
        "baseline": ("#d62728", "o", "Baseline (Word TF-IDF + LR)"),
        "char_ngram": ("#ff7f0e", "s", "Char N-Gram (2-5) + LR"),
        "hardened": ("#2ca02c", "^", "Hardened (Normalize + Adv Retrain)"),
    }

    plt.figure(figsize=(8.5, 5.0))
    for res in results_by_model:
        key = res["model"]
        color, marker, label = styles.get(key, ("#1f77b4", "d", key))
        recalls_pct = [r * 100.0 for r in res["recall_curve"]]
        plt.plot(rounds, recalls_pct, marker=marker, linewidth=2.2, markersize=5, color=color, label=label)

    plt.title("GrinchProof Robustness Curve: Spam Recall vs Adaptive Attack Rounds", fontsize=12, fontweight="bold")
    plt.xlabel("Adaptive Attack Round (0 = Clean Test Spam)", fontsize=10.5)
    plt.ylabel("Spam Recall (%)", fontsize=10.5)
    plt.xticks(rounds[::2])
    plt.ylim(-2, 105)
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_metrics_tables(results_by_model: list[dict[str, Any]]) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for res in results_by_model:
        rows.append(
            {
                "model": res["model"],
                "threshold": round(res["threshold"], 2),
                "clean_f1": round(res["clean"]["f1"], 4),
                "clean_precision": round(res["clean"]["precision"], 4),
                "clean_recall": round(res["clean"]["recall"], 4),
                "clean_ham_fpr": round(res["clean"]["ham_fpr"], 4),
                "attacked_f1": round(res["attacked"]["f1"], 4),
                "attacked_precision": round(res["attacked"]["precision"], 4),
                "attacked_recall": round(res["attacked"]["recall"], 4),
                "attacked_ham_fpr": round(res["attacked"]["ham_fpr"], 4),
                "recall_drop": round(res["recall_drop"], 4),
                "ms_per_msg": round(res["ms_per_msg"], 4),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_CSV_PATH, index=False, encoding="utf-8")

    md_lines = [
        "| Model | Threshold | Clean F1 | Clean Precision | Clean Recall | Clean Ham FPR | Attacked F1 | Attacked Recall | Recall Drop | ms/msg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['clean_f1']:.4f} | {r['clean_precision']:.4f} | "
            f"{r['clean_recall']:.4f} | {r['clean_ham_fpr']:.4f} | {r['attacked_f1']:.4f} | "
            f"{r['attacked_recall']:.4f} | {r['recall_drop']:.4f} | {r['ms_per_msg']:.4f} |"
        )
    METRICS_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


def run_evaluation() -> None:
    """Run final evaluation once on untouched test.csv."""
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8")

    baseline = load(BASELINE_MODEL_PATH)
    char_ngram = load(CHAR_NGRAM_MODEL_PATH)
    hardened = load(HARDENED_MODEL_PATH)

    res_base = _evaluate_model_clean_and_attacked("baseline", baseline, test_df, seed=SEED)
    res_char = _evaluate_model_clean_and_attacked("char_ngram", char_ngram, test_df, seed=SEED)
    res_hard = _evaluate_model_clean_and_attacked("hardened", hardened, test_df, seed=SEED)

    all_results = [res_base, res_char, res_hard]
    metrics_df = _save_metrics_tables(all_results)
    _plot_robustness_curve(all_results, ROBUSTNESS_CURVE_PATH)

    combined_logs = res_base["log_records"] + res_char["log_records"] + res_hard["log_records"]
    write_grinch_log(combined_logs, GRINCH_LOG_PATH)

    print("\n=== Clean vs Attacked Test Metrics ===")
    print(metrics_df.to_string(index=False))

    # S3: Generalisation check with held-out trick only
    if HARDENED_HOLDOUT_MODEL_PATH.exists():
        holdout_model = load(HARDENED_HOLDOUT_MODEL_PATH)
        non_holdout = [t for t in TRICKS if t != HOLDOUT_TRICK]
        res_s3 = _evaluate_model_clean_and_attacked(
            f"hardened_holdout(no_{HOLDOUT_TRICK})",
            holdout_model,
            test_df,
            exclude_tricks=non_holdout,
            seed=SEED,
        )
        print(
            f"\n=== S3 Generalisation Check (held out '{HOLDOUT_TRICK}' during hardening, attacked with '{HOLDOUT_TRICK}' only) ==="
        )
        print(
            f"Clean Recall={res_s3['clean']['recall']:.4f} | Attacked Recall={res_s3['attacked']['recall']:.4f} | "
            f"Recall Drop={res_s3['recall_drop']:.4f} | Ham FPR={res_s3['clean']['ham_fpr']:.4f}"
        )

    # B1: Per-language breakdown on test spam (for languages present in test split)
    lang_stats: dict[str, list[tuple[bool, bool]]] = {}
    for lang, c_ok, a_ok in res_hard["spam_lang_outcomes"]:
        lang_stats.setdefault(lang, []).append((c_ok, a_ok))
    print("\n=== Multilingual Test Spam Breakdown (Hardened Model) ===")
    for lang, outcomes in sorted(lang_stats.items()):
        n = len(outcomes)
        clean_r = sum(1 for c, _ in outcomes if c) / n
        att_r = sum(1 for _, a in outcomes if a) / n
        print(f"lang={lang:>7} | n={n:3d} | clean_recall={clean_r:.4f} | attacked_recall={att_r:.4f}")

    # Pick one concrete failure example from hardened model
    hard_slipped = [rec for rec in res_hard["log_records"] if rec["slipped_through"]]
    if hard_slipped:
        fail_ex = hard_slipped[0]
        fail_desc = (
            f"id={fail_ex['id']} (tricks={fail_ex['tricks']}, score {fail_ex['score_before']:.3f} -> "
            f"{fail_ex['score_after']:.3f}): \"{fail_ex['rewrite'][:120]}\""
        )
    else:
        lowest = min(res_hard["log_records"], key=lambda r: r["score_after"])
        fail_desc = (
            f"0 slipped through; lowest score id={lowest['id']} ({lowest['score_after']:.3f}): "
            f"\"{lowest['rewrite'][:120]}\""
        )

    # Print REQUIREMENTS.md Section 10 checklist with actual numbers
    n_test = len(test_df)
    n_test_ham = int((test_df["label"] == 0).sum())
    n_test_spam = int((test_df["label"] == 1).sum())
    print("\n=== REQUIREMENTS.md Section 10 Checklist ===")
    print(
        f"- [x] F1 (spam) on clean test: baseline {res_base['clean']['f1']:.4f} , "
        f"char n-gram {res_char['clean']['f1']:.4f} , hardened {res_hard['clean']['f1']:.4f}"
    )
    print(
        f"- [x] Recall (spam) on attacked test: baseline {res_base['attacked']['recall']:.4f} , "
        f"char n-gram {res_char['attacked']['recall']:.4f} , hardened {res_hard['attacked']['recall']:.4f}"
    )
    print(
        f"- [x] Drop in recall under attack: before hardening {res_base['recall_drop']:.4f} "
        f"(char_ngram {res_char['recall_drop']:.4f}) , after hardening {res_hard['recall_drop']:.4f}"
    )
    print(
        f"- [x] False-positive rate on ham (clean test): baseline {res_base['clean']['ham_fpr']:.4f} , "
        f"char n-gram {res_char['clean']['ham_fpr']:.4f} , hardened {res_hard['clean']['ham_fpr']:.4f}"
    )
    print(
        f"- [x] Time per message (ms): baseline {res_base['ms_per_msg']:.4f} , "
        f"char n-gram {res_char['ms_per_msg']:.4f} , hardened {res_hard['ms_per_msg']:.4f}"
    )
    print(f"- [x] Test set size: {n_test} ({n_test_ham} ham, {n_test_spam} spam)")
    print(f"- [x] One failure example that still slips through: {fail_desc}")


if __name__ == "__main__":
    run_evaluation()
