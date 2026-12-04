from src.evaluation.metrics import binary_metrics


def test_metrics_basic():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    result = binary_metrics(y, scores, threshold=0.5)
    assert result["roc_auc"] == 1.0
    assert result["precision"] == 1.0
