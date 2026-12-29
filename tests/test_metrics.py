import pytest

from aquaponds.metrics import challenge_score


def test_perfect_predictions_score_one():
    assert challenge_score([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])[0] == pytest.approx(1.0)


def test_weights_are_0_6_f1_and_0_4_auc():
    # Predicted classes [0, 1, 0, 1] -> F1 = 0.5; 3 of 4 positive-negative pairs ordered -> AUC = 0.75.
    score, f1, auc = challenge_score([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert f1 == pytest.approx(0.5)
    assert auc == pytest.approx(0.75)
    assert score == pytest.approx(0.6 * 0.5 + 0.4 * 0.75)


def test_threshold_is_inclusive_at_0_5():
    _, f1, _ = challenge_score([1, 0], [0.5, 0.2])
    assert f1 == pytest.approx(1.0)
