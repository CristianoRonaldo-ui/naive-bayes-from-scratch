"""Command-line interface for the Naive Bayes spam classifier."""

import argparse

from data_loader import load_messages, remove_duplicates, split_data
from metrics import confusion_counts, evaluate
from naive_bayes import NaiveBayesClassifier


def main():
    """Train the model, then evaluate it or classify one message."""
    parser = argparse.ArgumentParser(description="Classify SMS messages as spam or ham.")
    parser.add_argument("--data", default="data/sms.tsv", help="path to the TSV dataset")
    parser.add_argument("--message", help="classify this message instead of evaluating")
    args = parser.parse_args()

    messages, labels = remove_duplicates(*load_messages(args.data))
    train_messages, train_labels, test_messages, test_labels = split_data(messages, labels)

    model = NaiveBayesClassifier()
    model.fit(train_messages, train_labels)

    if args.message:
        print("Prediction:", model.predict(args.message))
        return

    predictions = [model.predict(message) for message in test_messages]
    tp, fp, fn, tn = confusion_counts(test_labels, predictions)

    print(f"Trained on {len(train_messages)} messages, tested on {len(test_messages)}")
    for name, value in evaluate(test_labels, predictions).items():
        print(f"{name:<10} {value:.4f}")
    print(f"Spam caught: {tp}, spam missed: {fn}, false alarms: {fp}")


if __name__ == "__main__":
    main()
