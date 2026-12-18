"""Integration tests for the Stitch Liquid Glass web backend (`app/web_app.py`)."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from app.web_app import create_app
from src.config import BASELINE_MODEL_PATH, CHAR_NGRAM_MODEL_PATH, HARDENED_MODEL_PATH

MODELS_PRESENT = (
    BASELINE_MODEL_PATH.exists()
    and CHAR_NGRAM_MODEL_PATH.exists()
    and HARDENED_MODEL_PATH.exists()
)


def test_index_serves_stitch_html() -> None:
    client = TestClient(create_app())
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "GrinchProof — Liquid Glass Workbench" in resp.text
    assert "/api/scan" in resp.text
    assert "/api/attack" in resp.text


@pytest.mark.skipif(not MODELS_PRESENT, reason="Saved models not present")
def test_bootstrap_metrics_and_grinch_log() -> None:
    client = TestClient(create_app())

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["models_ready"] is True

    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    data = boot.json()
    assert set(data["thresholds"].keys()) == {"baseline", "char_ngram", "hardened"}
    assert len(data["available_tricks"]) == 7
    assert len(data["metrics"]) == 3
    assert len(data["grinch_log"]) >= 69

    curve = client.get("/api/robustness-curve.png")
    assert curve.status_code == 200
    assert curve.headers["content-type"] == "image/png"


@pytest.mark.skipif(not MODELS_PRESENT, reason="Saved models not present")
def test_scan_and_attack_endpoints() -> None:
    client = TestClient(create_app())

    scam_text = (
        "CONGRATULATIONS! You have won a $1000 gift voucher in our Winter Draw. "
        "Urgent: click hxxp://prize-claim-now.example to claim your free cash prize!"
    )
    scan_resp = client.post("/api/scan", json={"text": scam_text})
    assert scan_resp.status_code == 200
    scan_data = scan_resp.json()
    assert scan_data["scores"]["baseline"] >= scan_data["thresholds"]["baseline"]
    assert scan_data["scores"]["hardened"] >= scan_data["thresholds"]["hardened"]
    assert "Flagged as spam" in scan_data["explanation"]

    ham_resp = client.post(
        "/api/scan",
        json={"text": "Hey, are we still meeting near the library at 5:30 PM?"},
    )
    assert ham_resp.status_code == 200
    ham_data = ham_resp.json()
    assert ham_data["scores"]["hardened"] < ham_data["thresholds"]["hardened"]

    short_resp = client.post("/api/scan", json={"text": "hi"})
    assert short_resp.status_code == 400

    long_resp = client.post("/api/scan", json={"text": "Urgent free prize claim " * 120})
    assert long_resp.status_code == 200
    assert long_resp.json()["truncated"] is True
    assert long_resp.json()["analyzed_length"] == 2000

    no_tricks = client.post("/api/attack", json={"text": scam_text, "tricks": []})
    assert no_tricks.status_code == 400

    atk_resp = client.post(
        "/api/attack",
        json={"text": scam_text, "tricks": ["leet_digits", "space_inject", "homoglyphs", "zero_width", "reword"]},
    )
    assert atk_resp.status_code == 200
    atk_data = atk_resp.json()
    assert atk_data["rewrite"] != scam_text
    assert atk_data["rounds"] >= 1
    assert atk_data["scores"]["baseline"] < atk_data["thresholds"]["baseline"]
    assert atk_data["scores"]["hardened"] >= atk_data["thresholds"]["hardened"]
