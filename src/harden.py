"""Adversarial hardening script (Task F) + S3 held-out trick model."""

from __future__ import annotations

import random

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

from src.attacker import adaptive_attack
from src.config import (
    CHAR_NGRAM_MODEL_PATH,
    DEFAULT_MAX_ATTACK_ROUNDS,
    HARDENED_HOLDOUT_MODEL_PATH,
    HARDENED_MODEL_PATH,
    HOLDOUT_TRICK,
    SEED,
    TRAIN_PATH,
    VAL_PATH,
)
from src.models import SpamDetector, load, save, train


def _generate_attacked_train_spam(
    train_spam_texts: list[str],
    detector: SpamDetector,
    seed: int,
    max_rounds: int = DEFAULT_MAX_ATTACK_ROUNDS,
    exclude_tricks: list[str] | None = None,
) -> list[str]:
    rng = random.Random(seed)
    attacked_texts: list[str] = []
    for text in train_spam_texts:
        best, _ = adaptive_attack(
            text=text,
            detector=detector,
            max_rounds=max_rounds,
            rng=rng,
            exclude_tricks=exclude_tricks,
        )
        if best and best != text:
            attacked_texts.append(best)
    return attacked_texts


def _build_augmented_train(train_df: pd.DataFrame, extra_spam_texts: list[str]) -> pd.DataFrame:
    if not extra_spam_texts:
        return train_df.copy()
    extra_df = pd.DataFrame(
        {
            "text": extra_spam_texts,
            "label": 1,
            "lang": "en",
            "source": "hardening_attack",
        }
    )
    combined = pd.concat([train_df, extra_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    return combined


def _val_summary(name: str, model: SpamDetector, val_df: pd.DataFrame) -> None:
    y_true = val_df["label"].astype(int).to_numpy()
    preds = model.predict(val_df["text"].astype(str).tolist())
    f1 = f1_score(y_true, preds, pos_label=1, zero_division=0)
    rec = recall_score(y_true, preds, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    print(f"[{name}] val: F1={f1:.4f} | recall={rec:.4f} | ham_FPR={fpr:.4f} | thresh={model.threshold:.2f}")


def run_hardening() -> tuple[SpamDetector, SpamDetector]:
    """Train hardened char n-gram model (2 rounds) and S3 holdout-trick model."""
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")

    if CHAR_NGRAM_MODEL_PATH.exists():
        base_char = load(CHAR_NGRAM_MODEL_PATH)
    else:
        base_char = train("char_ngram", train_df, val_df=val_df, use_normalize=False, seed=SEED)
        save(base_char, CHAR_NGRAM_MODEL_PATH)

    train_spam = train_df[train_df["label"] == 1]["text"].astype(str).tolist()

    # Round 1: attack initial char_ngram model on train spam only
    r1_attacked = _generate_attacked_train_spam(train_spam, base_char, seed=SEED)
    aug_r1 = _build_augmented_train(train_df, r1_attacked)
    hardened_r1 = train("hardened", aug_r1, val_df=val_df, use_normalize=True, seed=SEED)
    print(f"Round 1 hardening: added {len(r1_attacked)} attacked train spam samples.")
    _val_summary("hardened_r1", hardened_r1, val_df)

    # Round 2: attack Round-1 hardened model on train spam and retrain
    r2_attacked = _generate_attacked_train_spam(train_spam, hardened_r1, seed=SEED + 1)
    aug_r2 = _build_augmented_train(train_df, r1_attacked + r2_attacked)
    hardened = train("hardened", aug_r2, val_df=val_df, use_normalize=True, seed=SEED)
    save(hardened, HARDENED_MODEL_PATH)
    print(f"Round 2 hardening: total unique train rows={len(aug_r2)}, saved {HARDENED_MODEL_PATH}")
    _val_summary("hardened_final", hardened, val_df)

    # S3 Generalisation check model: exclude HOLDOUT_TRICK during hardening
    holdout_r1 = _generate_attacked_train_spam(
        train_spam,
        base_char,
        seed=SEED + 10,
        exclude_tricks=[HOLDOUT_TRICK],
    )
    aug_holdout = _build_augmented_train(train_df, holdout_r1)
    hardened_holdout_r1 = train("hardened_holdout", aug_holdout, val_df=val_df, use_normalize=True, seed=SEED)
    holdout_r2 = _generate_attacked_train_spam(
        train_spam,
        hardened_holdout_r1,
        seed=SEED + 11,
        exclude_tricks=[HOLDOUT_TRICK],
    )
    aug_holdout_r2 = _build_augmented_train(train_df, holdout_r1 + holdout_r2)
    hardened_holdout = train("hardened_holdout", aug_holdout_r2, val_df=val_df, use_normalize=True, seed=SEED)
    save(hardened_holdout, HARDENED_HOLDOUT_MODEL_PATH)
    print(f"S3 holdout hardening (excluded={HOLDOUT_TRICK}): saved {HARDENED_HOLDOUT_MODEL_PATH}")
    _val_summary("hardened_holdout", hardened_holdout, val_df)

    return hardened, hardened_holdout


if __name__ == "__main__":
    run_hardening()
