"""Open the demo page without a browser, submit the form and read the result."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_shows_an_estimate():
    app = AppTest.from_file(APP, default_timeout=180).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert [metric.label for metric in app.metric] == ["Price band", "Estimated price"]


def test_app_says_when_the_two_models_disagree():
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.selectbox[0].set_value("Maruti")  # predicted Budget, but the estimated price is just above it
    app.button[0].click().run()
    assert "disagree" in app.info[0].value
