from streamlit.testing.v1 import AppTest
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def test_initial_frontend_state():
    at = AppTest.from_file(APP_PATH).run(timeout=10)

    assert not at.exception
    assert at.title[0].value == "NLP duygu analizi 🤖"
    assert at.text_area(key="analysis_text")


def test_positive_analysis():
    at = AppTest.from_file(APP_PATH).run(timeout=10)
    at.text_area(key="analysis_text").set_value(
        "Bu harika bir deneyim, gerçekten çok güzel"
    )
    at.button[1].click().run(timeout=10)

    assert not at.exception
    assert at.subheader
