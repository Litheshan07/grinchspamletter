"""Spam detector models (baseline TF-IDF word n-grams and char n-grams)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.config import SEED
from src.normalize import normalize


@dataclass
class SpamDetector:
    """Self-contained spam detector pipeline with optional normalisation and tuned threshold."""

    model_name: str
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    use_normalize: bool = False
    threshold: float = 0.50

    def _preprocess(self, texts: Iterable[str]) -> list[str]:
        items = ["" if t is None else str(t) for t in texts]
        if self.use_normalize:
            return [normalize(t) for t in items]
        return items

    def predict_proba(self, texts: Sequence[str] | Iterable[str]) -> np.ndarray:
        """Return spam probability (class 1) for each input text."""
        processed = self._preprocess(texts)
        features = self.vectorizer.transform(processed)
        return self.classifier.predict_proba(features)[:, 1]

    def proba(self, text: str) -> float:
        """Return spam probability for a single message."""
        return float(self.predict_proba([text])[0])

    def predict(self, texts: Sequence[str] | Iterable[str]) -> np.ndarray:
        """Return binary predictions (0=ham, 1=spam) using the tuned threshold."""
        probs = self.predict_proba(texts)
        return (probs >= self.threshold).astype(int)


def _build_vectorizer(model_name: str) -> TfidfVectorizer:
    if model_name == "baseline":
        return TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2)
    if model_name in ("char_ngram", "hardened", "hardened_holdout"):
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    raise ValueError(f"Unknown model_name: {model_name}")


def tune_threshold(
    detector: SpamDetector,
    val_df: pd.DataFrame,
    max_ham_fpr: float = 0.03,
) -> float:
    """Pick the decision threshold on validation data only.

    Maximises spam F1 while preferring thresholds that keep ham FPR <= max_ham_fpr.
    """
    y_true = val_df["label"].astype(int).to_numpy()
    probs = detector.predict_proba(val_df["text"].astype(str).tolist())

    best_t_guarded = 0.50
    best_f1_guarded = -1.0
    best_t_any = 0.50
    best_f1_any = -1.0

    ham_mask = y_true == 0
    for t in np.arange(0.25, 0.86, 0.02):
        preds = (probs >= t).astype(int)
        f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        fpr = float((preds[ham_mask] == 1).mean()) if ham_mask.any() else 0.0

        if f1 > best_f1_any:
            best_f1_any = f1
            best_t_any = float(round(t, 2))
        if fpr <= max_ham_fpr and f1 > best_f1_guarded:
            best_f1_guarded = f1
            best_t_guarded = float(round(t, 2))

    chosen = best_t_guarded if best_f1_guarded >= 0.0 else best_t_any
    detector.threshold = chosen
    return chosen


def train(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    use_normalize: bool = False,
    seed: int = SEED,
) -> SpamDetector:
    """Train a SpamDetector on `train_df` and optionally tune threshold on `val_df`."""
    vectorizer = _build_vectorizer(model_name)
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )

    detector = SpamDetector(
        model_name=model_name,
        vectorizer=vectorizer,
        classifier=classifier,
        use_normalize=use_normalize,
        threshold=0.50,
    )

    train_texts = detector._preprocess(train_df["text"].astype(str).tolist())
    y_train = train_df["label"].astype(int).to_numpy()

    X_train = vectorizer.fit_transform(train_texts)
    classifier.fit(X_train, y_train)

    if val_df is not None and len(val_df) > 0:
        tune_threshold(detector, val_df)

    return detector


def predict_proba(model: SpamDetector, texts: Sequence[str] | Iterable[str]) -> np.ndarray:
    """Return spam probability array for texts."""
    return model.predict_proba(texts)


def save(model: SpamDetector, path: Path) -> None:
    """Persist trained SpamDetector to disk as a module-independent payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model.model_name,
        "vectorizer": model.vectorizer,
        "classifier": model.classifier,
        "use_normalize": model.use_normalize,
        "threshold": float(model.threshold),
    }
    joblib.dump(payload, path)


def load(path: Path) -> SpamDetector:
    """Load trained SpamDetector from disk."""
    obj = joblib.load(path)
    if isinstance(obj, SpamDetector):
        return obj
    return SpamDetector(
        model_name=obj["model_name"],
        vectorizer=obj["vectorizer"],
        classifier=obj["classifier"],
        use_normalize=bool(obj["use_normalize"]),
        threshold=float(obj["threshold"]),
    )


def train_base_models() -> tuple[SpamDetector, SpamDetector]:
    """Train and save baseline and char_ngram models using train.csv and val.csv."""
    from sklearn.metrics import confusion_matrix, recall_score
    from src.config import BASELINE_MODEL_PATH, CHAR_NGRAM_MODEL_PATH, TRAIN_PATH, VAL_PATH

    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    val_df = pd.read_csv(VAL_PATH, encoding="utf-8")

    baseline = train("baseline", train_df, val_df=val_df, use_normalize=False, seed=SEED)
    save(baseline, BASELINE_MODEL_PATH)

    char_ngram = train("char_ngram", train_df, val_df=val_df, use_normalize=False, seed=SEED)
    save(char_ngram, CHAR_NGRAM_MODEL_PATH)

    y_val = val_df["label"].astype(int).to_numpy()
    for name, mdl in (("baseline", baseline), ("char_ngram", char_ngram)):
        preds = mdl.predict(val_df["text"].astype(str).tolist())
        f1 = f1_score(y_val, preds, pos_label=1, zero_division=0)
        rec = recall_score(y_val, preds, pos_label=1, zero_division=0)
        tn, fp, _, _ = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        print(f"[{name}] val: F1={f1:.4f} | recall={rec:.4f} | ham_FPR={fpr:.4f} | thresh={mdl.threshold:.2f}")

    return baseline, char_ngram


if __name__ == "__main__":
    train_base_models()
