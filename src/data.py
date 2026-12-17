"""Data loading, merging, deduplication, and stratified 80/10/10 splitting."""

from __future__ import annotations

import os

# Avoid hf_xet hangs and Windows symlink noise during reproducible setup
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from pathlib import Path
from typing import Tuple

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.config import (
    OWN_SCAM_PATH,
    RAW_DIR,
    SEED,
    SPLITS_DIR,
    TEST_OF_VAL_TEST_FRACTION,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
    VAL_TEST_FRACTION,
)


def load_sms_spam(cache_dir: Path | None = RAW_DIR) -> pd.DataFrame:
    """Load the UCI SMS Spam Collection from Hugging Face (`ucirvine/sms_spam`)."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    cache_arg = str(cache_dir) if cache_dir else None
    try:
        ds = load_dataset("ucirvine/sms_spam", split="train", cache_dir=cache_arg)
    except Exception:
        ds = load_dataset("sms_spam", split="train", cache_dir=cache_arg)
    df = ds.to_pandas()
    if "sms" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"sms": "text"})
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df["lang"] = "en"
    df["source"] = "sms_spam"
    return df


def load_own_scams(path: Path = OWN_SCAM_PATH) -> pd.DataFrame:
    """Load synthetic multi-language scam messages from CSV."""
    df = pd.read_csv(path, encoding="utf-8")
    required = {"text", "label", "lang"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    df = df[["text", "label", "lang"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df["lang"] = df["lang"].astype(str).str.strip()
    df["source"] = "own"
    return df


def merge_and_deduplicate(sms_df: pd.DataFrame, own_df: pd.DataFrame) -> pd.DataFrame:
    """Combine public and synthetic datasets and drop exact duplicate texts."""
    combined = pd.concat([sms_df, own_df], ignore_index=True)
    combined = combined[combined["text"].str.len() > 0].copy()
    combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    return combined


def split_dataframe(
    df: pd.DataFrame,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a deterministic stratified 80/10/10 split on `label`."""
    train_df, temp_df = train_test_split(
        df,
        test_size=VAL_TEST_FRACTION,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_OF_VAL_TEST_FRACTION,
        random_state=seed,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def print_split_summary(name: str, df: pd.DataFrame) -> None:
    """Print row and class counts for a split."""
    counts = df["label"].value_counts().to_dict()
    ham = counts.get(0, 0)
    spam = counts.get(1, 0)
    own_count = int((df["source"] == "own").sum()) if "source" in df.columns else 0
    print(f"{name:>5}: total={len(df):4d} | ham(0)={ham:4d} | spam(1)={spam:3d} | own_scams={own_count:2d}")


def prepare_splits(seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, merge, deduplicate, split 80/10/10, and save CSVs under data/splits/."""
    sms_df = load_sms_spam()
    own_df = load_own_scams()
    merged = merge_and_deduplicate(sms_df, own_df)
    train_df, val_df, test_df = split_dataframe(merged, seed=seed)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    val_df.to_csv(VAL_PATH, index=False, encoding="utf-8")
    test_df.to_csv(TEST_PATH, index=False, encoding="utf-8")

    print(f"Merged deduplicated dataset: {len(merged)} rows (from {len(sms_df)} sms_spam + {len(own_df)} own)")
    print_split_summary("train", train_df)
    print_split_summary("val", val_df)
    print_split_summary("test", test_df)
    return train_df, val_df, test_df


if __name__ == "__main__":
    prepare_splits()
