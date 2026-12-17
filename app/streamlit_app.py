"""GrinchProof offline Streamlit demo UI (Task I).

Loads pre-trained models from `models/` only. Never trains in the UI and never
logs or stores text typed by users.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.attacker import adaptive_attack
from src.config import (
    BASELINE_MODEL_PATH,
    DEFAULT_MAX_ATTACK_ROUNDS,
    HARDENED_MODEL_PATH,
    METRICS_CSV_PATH,
    ROBUSTNESS_CURVE_PATH,
    SEED,
)
from src.explain import explain
from src.models import SpamDetector, load

MAX_INPUT_CHARS = 2000

EXAMPLES: dict[str, str] = {
    "Clean ham": "Hey, are we still meeting near the library at 5:30 PM? Bring your laptop charger if you have an extra.",
    "Obvious scam": "CONGRATULATIONS! You have won a $1000 gift voucher in our Winter Draw. Urgent: click hxxp://prize-claim-now.example to claim your free cash prize!",
    "Tanglish scam": "Ungalukku 50000 rooba lottery prize kidaithullathu! Udane claim panna hxxp://tanglish-prize.example link click pannunga.",
}


@st.cache_resource
def load_models() -> tuple[SpamDetector | None, SpamDetector | None]:
    baseline = load(BASELINE_MODEL_PATH) if BASELINE_MODEL_PATH.exists() else None
    hardened = load(HARDENED_MODEL_PATH) if HARDENED_MODEL_PATH.exists() else None
    return baseline, hardened


def _render_verdict_card(title: str, model: SpamDetector, text: str) -> tuple[str, float]:
    prob = float(model.proba(text))
    is_spam = prob >= float(model.threshold)
    label = "SPAM" if is_spam else "HAM"
    reason = explain(text, model)

    with st.container(border=True):
        st.subheader(title)
        if is_spam:
            st.error(f"**Verdict: {label}** — Spam probability: **{prob:.1%}** (threshold {model.threshold:.2f})")
        else:
            st.success(f"**Verdict: {label}** — Spam probability: **{prob:.1%}** (threshold {model.threshold:.2f})")
        st.caption(reason)
    return label, prob


def main() -> None:
    st.set_page_config(page_title="GrinchProof — Spam & Adversarial Scam Detector", layout="wide")
    st.title("GrinchProof: Adversarial SMS Scam Detector")
    st.caption("HackNorth Polar Edition (Problem 1.1) — Offline demo from saved models. Entered text is never stored or logged.")

    baseline, hardened = load_models()
    if baseline is None or hardened is None:
        st.error(
            "Saved models not found in `models/`. Run the training and hardening pipeline first "
            "(`python -m src.data`, `python -m src.models`, `python -m src.harden`)."
        )
        return

    tab_demo, tab_results = st.tabs(["Live Detector & Grinch Attack", "Results"])

    with tab_demo:
        if "msg_input" not in st.session_state:
            st.session_state["msg_input"] = EXAMPLES["Obvious scam"]
        if "attack_result" not in st.session_state:
            st.session_state["attack_result"] = None

        col_btn1, col_btn2, col_btn3 = st.columns(3)
        if col_btn1.button("Example: Clean ham", use_container_width=True):
            st.session_state["msg_input"] = EXAMPLES["Clean ham"]
            st.session_state["attack_result"] = None
        if col_btn2.button("Example: Obvious scam", use_container_width=True):
            st.session_state["msg_input"] = EXAMPLES["Obvious scam"]
            st.session_state["attack_result"] = None
        if col_btn3.button("Example: Tanglish scam", use_container_width=True):
            st.session_state["msg_input"] = EXAMPLES["Tanglish scam"]
            st.session_state["attack_result"] = None

        raw_text = st.text_area(
            "Paste or type a text message",
            key="msg_input",
            height=110,
            placeholder="Enter an SMS or chat message to test...",
        )

        clean_text = (raw_text or "").strip()
        if not clean_text:
            st.info("Enter or select a message above to inspect Baseline vs Hardened predictions.")
            return

        if len(clean_text) > MAX_INPUT_CHARS:
            st.warning(f"Input is {len(clean_text)} characters; analyzing the first {MAX_INPUT_CHARS} characters.")
            clean_text = clean_text[:MAX_INPUT_CHARS]

        c1, c2 = st.columns(2)
        with c1:
            _render_verdict_card("Baseline (Word TF-IDF + LR)", baseline, clean_text)
        with c2:
            _render_verdict_card("Hardened (Normalize + Char N-Gram + Adv Retrain)", hardened, clean_text)

        st.divider()
        if st.button("Grinch attack", type="primary"):
            rng = random.Random(SEED)
            rewrite, history = adaptive_attack(
                clean_text,
                baseline,
                max_rounds=DEFAULT_MAX_ATTACK_ROUNDS,
                rng=rng,
            )
            tricks_used = sorted({t for step in history for t in step["tricks"]})
            st.session_state["attack_result"] = {
                "source_text": clean_text,
                "rewrite": rewrite,
                "rounds": len(history),
                "tricks": tricks_used,
            }

        attack_res = st.session_state.get("attack_result")
        if attack_res and attack_res.get("source_text") == clean_text:
            st.subheader("Grinch Attack Result (Adaptive Rewrite vs Baseline)")
            tricks_label = ", ".join(attack_res["tricks"]) if attack_res["tricks"] else "none (already below baseline threshold)"
            st.markdown(f"**Rounds run:** `{attack_res['rounds']}` | **Tricks applied:** `{tricks_label}`")
            st.code(attack_res["rewrite"], language=None)

            ac1, ac2 = st.columns(2)
            with ac1:
                _render_verdict_card("Baseline After Attack", baseline, attack_res["rewrite"])
            with ac2:
                _render_verdict_card("Hardened After Attack", hardened, attack_res["rewrite"])

    with tab_results:
        st.subheader("Clean vs Attacked Test Metrics")
        if METRICS_CSV_PATH.exists():
            metrics_df = pd.read_csv(METRICS_CSV_PATH, encoding="utf-8")
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `python -m src.evaluate` to generate `results/metrics_clean_vs_attacked.csv`.")

        st.subheader("Robustness Curve (Spam Recall vs Attack Rounds)")
        if ROBUSTNESS_CURVE_PATH.exists():
            st.image(str(ROBUSTNESS_CURVE_PATH), use_container_width=True)
        else:
            st.info("Run `python -m src.evaluate` to generate `results/robustness_curve.png`.")


if __name__ == "__main__":
    main()
