from backend.model.sentiment import SentimentService


def test_positive_english_text():
    result = SentimentService().predict("This is an excellent and wonderful product")

    assert result.label == "POZİTİF"
    assert 0.5 < result.score <= 0.95


def test_negative_turkish_text():
    result = SentimentService().predict("Bu ürün berbat ve çok kötü")

    assert result.label == "NEGATİF"
    assert 0.5 < result.score <= 0.95


def test_neutral_text():
    result = SentimentService().predict("Bugün toplantı saat üçte")

    assert result.label == "NÖTR"
    assert result.score == 0.5


def test_empty_text_is_rejected():
    try:
        SentimentService().predict("   ")
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("Empty text should raise ValueError")
