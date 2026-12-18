"""GrinchProof offline web backend serving the Stitch Liquid Glass frontend.

Loads pre-trained models from `models/` and pre-computed evaluation outputs
from `results/` only. Never trains in the UI and never logs or stores text
entered by users.
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.attacker import TRICKS, adaptive_attack, apply_tricks
from src.config import (
    BASELINE_MODEL_PATH,
    CHAR_NGRAM_MODEL_PATH,
    DEFAULT_MAX_ATTACK_ROUNDS,
    GRINCH_LOG_PATH,
    HARDENED_MODEL_PATH,
    METRICS_CSV_PATH,
    ROBUSTNESS_CURVE_PATH,
    SEED,
)
from src.explain import explain
from src.models import SpamDetector, load

STITCH_DIR: Path = ROOT_DIR / "stitch_intentional_ui_design_framework"
INDEX_HTML_PATH: Path = STITCH_DIR / "code.html"
MAX_INPUT_CHARS: int = 2000
MIN_INPUT_CHARS: int = 4


class ModelRegistry:
    """In-memory read-only container for the three pre-trained detectors."""

    def __init__(self) -> None:
        self.baseline: SpamDetector | None = None
        self.char_ngram: SpamDetector | None = None
        self.hardened: SpamDetector | None = None

    def ensure_loaded(self) -> None:
        if self.baseline is None and BASELINE_MODEL_PATH.exists():
            self.baseline = load(BASELINE_MODEL_PATH)
        if self.char_ngram is None and CHAR_NGRAM_MODEL_PATH.exists():
            self.char_ngram = load(CHAR_NGRAM_MODEL_PATH)
        if self.hardened is None and HARDENED_MODEL_PATH.exists():
            self.hardened = load(HARDENED_MODEL_PATH)

    def all_ready(self) -> bool:
        self.ensure_loaded()
        return all(m is not None for m in (self.baseline, self.char_ngram, self.hardened))

    def as_dict(self) -> dict[str, SpamDetector]:
        self.ensure_loaded()
        missing = [
            name
            for name, model in (
                ("baseline", self.baseline),
                ("char_ngram", self.char_ngram),
                ("hardened", self.hardened),
            )
            if model is None
        ]
        if missing:
            raise FileNotFoundError(
                f"Saved model(s) not found in models/: {', '.join(missing)}. "
                "Run `python -m src.data`, `python -m src.models`, and `python -m src.harden` first."
            )
        assert self.baseline is not None
        assert self.char_ngram is not None
        assert self.hardened is not None
        return {
            "baseline": self.baseline,
            "char_ngram": self.char_ngram,
            "hardened": self.hardened,
        }


REGISTRY = ModelRegistry()


def _validate_text(raw_text: Any) -> tuple[str, bool, int]:
    """Validate and bound user SMS input without storing or logging it."""
    if not isinstance(raw_text, str):
        raise ValueError("Request body must include a string 'text' field.")
    stripped = raw_text.strip()
    if len(stripped) < MIN_INPUT_CHARS:
        raise ValueError(
            f"Provide at least {MIN_INPUT_CHARS} characters of synthetic SMS text before running the scan."
        )
    orig_len = len(stripped)
    truncated = orig_len > MAX_INPUT_CHARS
    return (stripped[:MAX_INPUT_CHARS] if truncated else stripped), truncated, orig_len


def _score_models(text: str, models: dict[str, SpamDetector]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    scores: dict[str, float] = {}
    thresholds: dict[str, float] = {}
    latencies_ms: dict[str, float] = {}
    for key, model in models.items():
        t0 = time.perf_counter()
        prob = float(model.proba(text))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scores[key] = round(prob, 6)
        thresholds[key] = round(float(model.threshold), 4)
        latencies_ms[key] = round(elapsed_ms, 4)
    return scores, thresholds, latencies_ms


def _clean_float(val: Any) -> float | None:
    try:
        num = float(val)
        return None if math.isnan(num) else num
    except (TypeError, ValueError):
        return None


def _read_metrics() -> list[dict[str, Any]]:
    if not METRICS_CSV_PATH.exists():
        return []
    df = pd.read_csv(METRICS_CSV_PATH, encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        rows.append(
            {
                "model": str(r["model"]),
                "threshold": _clean_float(r["threshold"]),
                "clean_f1": _clean_float(r["clean_f1"]),
                "clean_precision": _clean_float(r["clean_precision"]),
                "clean_recall": _clean_float(r["clean_recall"]),
                "clean_ham_fpr": _clean_float(r["clean_ham_fpr"]),
                "attacked_f1": _clean_float(r["attacked_f1"]),
                "attacked_precision": _clean_float(r["attacked_precision"]),
                "attacked_recall": _clean_float(r["attacked_recall"]),
                "attacked_ham_fpr": _clean_float(r["attacked_ham_fpr"]),
                "recall_drop": _clean_float(r["recall_drop"]),
                "ms_per_msg": _clean_float(r["ms_per_msg"]),
            }
        )
    return rows


def _read_grinch_log() -> list[dict[str, Any]]:
    if not GRINCH_LOG_PATH.exists():
        return []
    df = pd.read_csv(GRINCH_LOG_PATH, encoding="utf-8")
    # Put slipped_through entries first, then deterministic id order
    df["_slipped_sort"] = (~df["slipped_through"].astype(bool)).astype(int)
    df = df.sort_values(by=["_slipped_sort", "id"], kind="mergesort")
    entries: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        entries.append(
            {
                "id": int(r["id"]),
                "model": str(r["model"]),
                "original": str(r["original"]),
                "rewrite": str(r["rewrite"]),
                "tricks": str(r["tricks"]),
                "score_before": _clean_float(r["score_before"]),
                "score_after": _clean_float(r["score_after"]),
                "slipped_through": bool(r["slipped_through"]),
            }
        )
    return entries


async def index(_request: Request) -> FileResponse:
    return FileResponse(
        INDEX_HTML_PATH,
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


async def health(_request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "models_ready": REGISTRY.all_ready(),
        }
    )


async def bootstrap(_request: Request) -> JSONResponse:
    try:
        models = REGISTRY.as_dict()
        thresholds = {k: round(float(m.threshold), 4) for k, m in models.items()}
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)

    metrics = _read_metrics()
    grinch_log = _read_grinch_log()
    spam_count = sum(1 for row in grinch_log if row["model"] == "hardened")

    return JSONResponse(
        {
            "thresholds": thresholds,
            "max_input_chars": MAX_INPUT_CHARS,
            "min_input_chars": MIN_INPUT_CHARS,
            "available_tricks": list(TRICKS.keys()),
            "metrics": metrics,
            "grinch_log": grinch_log,
            "spam_eval_count": spam_count,
            "has_robustness_curve": ROBUSTNESS_CURVE_PATH.exists(),
        }
    )


async def robustness_curve(_request: Request) -> JSONResponse | FileResponse:
    if not ROBUSTNESS_CURVE_PATH.exists():
        return JSONResponse({"error": "Robustness curve image not found."}, status_code=404)
    return FileResponse(ROBUSTNESS_CURVE_PATH, media_type="image/png")


async def scan(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    try:
        clean_text, truncated, orig_len = _validate_text(payload.get("text"))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        models = REGISTRY.as_dict()
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)

    scores, thresholds, latencies_ms = _score_models(clean_text, models)
    explanation = explain(clean_text, models["hardened"])

    return JSONResponse(
        {
            "text_length": orig_len,
            "truncated": truncated,
            "analyzed_length": len(clean_text),
            "scores": scores,
            "thresholds": thresholds,
            "latencies_ms": latencies_ms,
            "explanation": explanation,
        }
    )


async def attack(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    try:
        clean_text, truncated, orig_len = _validate_text(payload.get("text"))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    requested_tricks = payload.get("tricks")
    if requested_tricks is None:
        selected_tricks = list(TRICKS.keys())
    elif isinstance(requested_tricks, list):
        selected_tricks = [str(t) for t in requested_tricks if str(t) in TRICKS]
    else:
        return JSONResponse({"error": "'tricks' must be a list of valid trick names."}, status_code=400)

    if not selected_tricks:
        return JSONResponse(
            {"error": "Select at least one Grinch attack trick before running a rewrite."},
            status_code=400,
        )

    try:
        models = REGISTRY.as_dict()
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)

    exclude_tricks = [t for t in TRICKS if t not in selected_tricks]
    rng = random.Random(SEED)

    before_scores, _, _ = _score_models(clean_text, models)
    rewrite, history = adaptive_attack(
        clean_text,
        models["baseline"],
        max_rounds=DEFAULT_MAX_ATTACK_ROUNDS,
        rng=rng,
        exclude_tricks=exclude_tricks,
    )

    already_bypassed_baseline = False
    if not history:
        already_bypassed_baseline = True
        rewrite, single_tricks = apply_tricks(
            clean_text,
            rng=random.Random(SEED),
            exclude_tricks=exclude_tricks,
            min_tricks=1,
            max_tricks=min(3, len(selected_tricks)),
        )
        tricks_used = sorted(set(single_tricks))
        rounds_run = 1
        note = "Baseline was already below threshold; applied a 1-pass rewrite with selected tricks."
    else:
        tricks_used = sorted({t for step in history for t in step["tricks"]})
        rounds_run = len(history)
        note = f"Adaptive attack ran {rounds_run} round(s) against Baseline."

    after_scores, thresholds, latencies_ms = _score_models(rewrite, models)
    explanation = explain(rewrite, models["hardened"])

    return JSONResponse(
        {
            "text_length": orig_len,
            "truncated": truncated,
            "rewrite": rewrite,
            "rounds": rounds_run,
            "tricks_used": tricks_used,
            "already_bypassed_baseline": already_bypassed_baseline,
            "note": note,
            "scores_before": before_scores,
            "scores": after_scores,
            "thresholds": thresholds,
            "latencies_ms": latencies_ms,
            "explanation": explanation,
        }
    )


def create_app() -> Starlette:
    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/bootstrap", bootstrap, methods=["GET"]),
        Route("/api/robustness-curve.png", robustness_curve, methods=["GET"]),
        Route("/api/scan", scan, methods=["POST"]),
        Route("/api/attack", attack, methods=["POST"]),
    ]
    if STITCH_DIR.exists():
        routes.append(Mount("/assets", app=StaticFiles(directory=str(STITCH_DIR)), name="stitch_assets"))
    app = Starlette(routes=routes)
    REGISTRY.ensure_loaded()
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("app.web_app:app", host="127.0.0.1", port=8000, reload=False)
