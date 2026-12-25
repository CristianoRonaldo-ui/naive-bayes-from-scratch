"""Check the from-scratch classifier against scikit-learn on the same split."""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from data_loader import load_messages, remove_duplicates, split_data
from metrics import evaluate
from naive_bayes import NaiveBayesClassifier
from tokenizer import tokenize


def main():
    """Train both models on the same data and compare their predictions."""
    messages, labels = remove_duplicates(*load_messages("data/sms.tsv"))
    train_messages, train_labels, test_messages, test_labels = split_data(messages, labels)

    model = NaiveBayesClassifier()
    model.fit(train_messages, train_labels)
    our_predictions = [model.predict(message) for message in test_messages]

    vectorizer = CountVectorizer(analyzer=tokenize)
    sklearn_model = MultinomialNB(alpha=1.0)
    sklearn_model.fit(vectorizer.fit_transform(train_messages), train_labels)
    sklearn_predictions = sklearn_model.predict(vectorizer.transform(test_messages))

    matches = sum(a == b for a, b in zip(our_predictions, sklearn_predictions))
    print(f"From scratch F1: {evaluate(test_labels, our_predictions)['f1']:.4f}")
    print(f"scikit-learn F1: {evaluate(test_labels, sklearn_predictions)['f1']:.4f}")
    print(f"Matching predictions: {matches}/{len(test_messages)}")


if __name__ == "__main__":
    main()
