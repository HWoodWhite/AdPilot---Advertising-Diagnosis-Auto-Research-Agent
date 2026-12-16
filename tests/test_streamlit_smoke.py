"""Smoke test ensuring Streamlit app initializes and renders cleanly without exceptions."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_cleanly() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.title) >= 1
    assert "AdPilot" in at.title[0].value
    assert len(at.metric) >= 11
