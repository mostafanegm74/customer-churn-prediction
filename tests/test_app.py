"""Runs the Streamlit app headless. Skipped until the model is trained (python -m src.train)."""
from pathlib import Path

import pytest

from src.predict import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run python -m src.train first")


def test_app_scores_one_customer():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
    risky = float(at.metric[0].value.rstrip("%"))
    at.slider[0].set_value(60)
    at.selectbox[0].set_value("Two year")
    at.run()
    assert float(at.metric[0].value.rstrip("%")) < risky  # long two-year customers churn less
