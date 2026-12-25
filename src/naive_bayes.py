"""Multinomial Naive Bayes text classifier, written from scratch."""

from collections import Counter

from tokenizer import tokenize


class NaiveBayesClassifier:
    """Learn word counts for each label from training messages."""

    def __init__(self):
        self.message_counts = Counter()
        self.word_counts = {}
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

    def word_probability(self, word, label):
        """Return P(word | label) with Laplace (add-one) smoothing."""
        count = self.word_counts[label][word] + 1
        total = self.word_counts[label].total() + len(self.vocabulary)
        return count / total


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
