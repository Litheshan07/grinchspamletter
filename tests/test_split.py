"""Unit tests for data splitting (Task A)."""

from pathlib import Path

import pandas as pd

from src.config import SEED, TEST_PATH, TRAIN_PATH, VAL_PATH
from src.data import split_dataframe


def _make_synthetic_df(n_ham: int = 160, n_spam: int = 40) -> pd.DataFrame:
    rows = [{"text": f"ham message {i}", "label": 0, "lang": "en", "source": "syn"} for i in range(n_ham)]
    rows += [{"text": f"spam message {i}", "label": 1, "lang": "en", "source": "syn"} for i in range(n_spam)]
    return pd.DataFrame(rows)


def test_split_ratios_and_disjointness() -> None:
    df = _make_synthetic_df()
    train_df, val_df, test_df = split_dataframe(df, seed=SEED)

    total = len(df)
    assert abs(len(train_df) / total - 0.80) < 0.02
    assert abs(len(val_df) / total - 0.10) < 0.02
    assert abs(len(test_df) / total - 0.10) < 0.02

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)


def test_split_determinism() -> None:
    df = _make_synthetic_df()
    tr1, va1, te1 = split_dataframe(df, seed=SEED)
    tr2, va2, te2 = split_dataframe(df, seed=SEED)

    assert tr1["text"].tolist() == tr2["text"].tolist()
    assert va1["text"].tolist() == va2["text"].tolist()
    assert te1["text"].tolist() == te2["text"].tolist()


def test_saved_splits_disjoint_and_sized() -> None:
    if not (TRAIN_PATH.exists() and VAL_PATH.exists() and TEST_PATH.exists()):
        return
    tr = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    va = pd.read_csv(VAL_PATH, encoding="utf-8")
    te = pd.read_csv(TEST_PATH, encoding="utf-8")

    tr_s = set(tr["text"].astype(str))
    va_s = set(va["text"].astype(str))
    te_s = set(te["text"].astype(str))

    assert tr_s.isdisjoint(va_s)
    assert tr_s.isdisjoint(te_s)
    assert va_s.isdisjoint(te_s)

    total = len(tr) + len(va) + len(te)
    assert abs(len(tr) / total - 0.80) < 0.01
    assert abs(len(va) / total - 0.10) < 0.01
    assert abs(len(te) / total - 0.10) < 0.01
