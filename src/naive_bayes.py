"""Multinomial Naive Bayes text classifier, written from scratch."""

import math
from collections import Counter

from tokenizer import tokenize


class NaiveBayesClassifier:
    """Learn word counts for each label from training messages."""

    def __init__(self):
        self.message_counts = Counter()
        self.word_counts = {}
        self.word_totals = {}
        self.vocabulary = set()

    def fit(self, messages, labels):
        """Count the messages and words that belong to each label."""
        for message, label in zip(messages, labels):
            self.message_counts[label] += 1

            if label not in self.word_counts:
                self.word_counts[label] = Counter()

            words = tokenize(message)
            self.word_counts[label].update(words)
            self.vocabulary.update(words)

        for label, counts in self.word_counts.items():
            self.word_totals[label] = counts.total()

    def word_probability(self, word, label):
        """Return P(word | label) with Laplace (add-one) smoothing."""
        count = self.word_counts[label][word] + 1
        total = self.word_totals[label] + len(self.vocabulary)
        return count / total

    def label_score(self, message, label):
        """Return the log score of a label for this message."""
        total_messages = self.message_counts.total()
        score = math.log(self.message_counts[label] / total_messages)

        for word in tokenize(message):
            if word in self.vocabulary:
                score += math.log(self.word_probability(word, label))

        return score

    def predict(self, message):
        """Return the label with the highest score."""
        return max(self.word_counts, key=lambda label: self.label_score(message, label))


if __name__ == "__main__":
    messages = [
        "win free prize",
        "free call",
        "call me later",
        "see you later",
        "free now call me",
    ]
    labels = ["spam", "spam", "ham", "ham", "ham"]

    model = NaiveBayesClassifier()
    model.fit(messages, labels)

    print("Messages:", dict(model.message_counts))
    print("Spam bag:", dict(model.word_counts["spam"]))
    print("Ham bag:", dict(model.word_counts["ham"]))
    print("Vocabulary size:", len(model.vocabulary))
    print("me | spam:", model.word_probability("me", "spam"))
    print("me | ham:", model.word_probability("me", "ham"))
    for text in ["free call", "free call me"]:
        print(text)
        print("  spam score:", model.label_score(text, "spam"))
        print("  ham score:", model.label_score(text, "ham"))
        print("  prediction:", model.predict(text))
