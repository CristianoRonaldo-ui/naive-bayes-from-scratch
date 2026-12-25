"""Tests for the Naive Bayes classifier, using a small example solved by hand."""

import pytest

from naive_bayes import NaiveBayesClassifier


@pytest.fixture
def model():
    """Return a classifier trained on five short messages."""
    messages = [
        "win free prize",
        "free call",
        "call me later",
        "see you later",
        "free now call me",
    ]
    labels = ["spam", "spam", "ham", "ham", "ham"]

    classifier = NaiveBayesClassifier()
    classifier.fit(messages, labels)
    return classifier


def test_fit_counts_words_per_label(model):
    assert model.word_counts["spam"]["free"] == 2
    assert model.word_counts["ham"]["me"] == 2
    assert len(model.vocabulary) == 9


def test_word_probability_uses_smoothing(model):
    assert model.word_probability("me", "spam") == pytest.approx(1 / 14)
    assert model.word_probability("me", "ham") == pytest.approx(3 / 19)


def test_predict_matches_hand_calculation(model):
    assert model.predict("free call") == "spam"
    assert model.predict("free call me") == "ham"


def test_unknown_words_do_not_change_the_score(model):
    assert model.label_score("free call zzz", "spam") == model.label_score("free call", "spam")


def test_long_message_does_not_underflow(model):
    assert model.predict("free " * 1000) == "spam"
