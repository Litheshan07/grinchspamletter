"""End-to-end headless UI tests for the Streamlit demo (Task I)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASELINE_MODEL_PATH, HARDENED_MODEL_PATH

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


@pytest.mark.skipif(
    not (BASELINE_MODEL_PATH.exists() and HARDENED_MODEL_PATH.exists()),
    reason="Saved models not present",
)
def test_streamlit_demo_examples_and_grinch_attack() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.error) >= 2  # Both Baseline & Hardened render SPAM via st.error on Obvious scam

    # Trigger Grinch attack button
    grinch_btn = next(b for b in at.button if b.label == "Grinch attack")
    grinch_btn.click().run()
    assert not at.exception
    assert len(at.code) >= 1  # Rewritten message rendered
    # After attack on obvious scam: baseline flips to HAM (success) while hardened catches SPAM (error)
    assert any("Baseline After Attack" in s.value for s in at.subheader)
    assert any("Hardened After Attack" in s.value for s in at.subheader)
    assert len(at.success) >= 1

    # Switch to Clean ham
    ham_btn = next(b for b in at.button if b.label == "Example: Clean ham")
    ham_btn.click().run()
    assert not at.exception
    assert len(at.success) >= 2
    assert len(at.error) == 0

    # Switch to Tanglish scam
    tanglish_btn = next(b for b in at.button if b.label == "Example: Tanglish scam")
    tanglish_btn.click().run()
    assert not at.exception
    assert len(at.error) >= 1  # Hardened catches Tanglish scam

    # Empty input handled gracefully
    at.text_area[0].set_value("   ").run()
    assert not at.exception
    assert len(at.info) >= 1

    # Very long input (> 2000 chars) handled gracefully with warning
    long_msg = "Urgent free prize claim " * 120
    at.text_area[0].set_value(long_msg).run()
    assert not at.exception
    assert len(at.warning) >= 1
