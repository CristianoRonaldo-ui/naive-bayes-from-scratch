"""Tests for the evaluation metrics."""

from metrics import confusion_counts, evaluate


def test_confusion_counts():
    actual = ["spam", "spam", "ham"]
    predicted = ["spam", "ham", "ham"]

    assert confusion_counts(actual, predicted) == (1, 0, 1, 1)


def test_precision_is_zero_when_nothing_is_flagged():
    actual = ["spam", "ham"]
    predicted = ["ham", "ham"]

    assert evaluate(actual, predicted)["precision"] == 0.0
