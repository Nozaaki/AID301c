from pathlib import Path
from src.logger import log_prediction


def test_logging_isolated_from_production(tmp_path):
    test_log = tmp_path / "test_predictions.csv"
    log_prediction(test_log, "singapore", 1, 0.8)
    assert test_log.exists()
    text = test_log.read_text(encoding="utf-8")
    assert "singapore" in text
    assert "probability" in text
