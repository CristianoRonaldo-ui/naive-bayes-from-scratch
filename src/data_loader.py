"""Load the SMS Spam Collection dataset from a TSV file."""

import random


def load_messages(path):
    """Read a TSV file and return two lists: messages and labels."""
    messages = []
    labels = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            label, message = line.rstrip("\n").split("\t", 1)
            labels.append(label)
            messages.append(message)

    return messages, labels


def remove_duplicates(messages, labels):
    """Keep the first copy of each message, ignoring case and extra spaces."""
    seen = set()
    unique_messages = []
    unique_labels = []

    for message, label in zip(messages, labels):
        key = " ".join(message.lower().split())
        if key not in seen:
            seen.add(key)
            unique_messages.append(message)
            unique_labels.append(label)

    return unique_messages, unique_labels


def split_data(messages, labels, test_ratio=0.2, seed=42):
    """Split into train and test sets, keeping the same label ratio in both."""
    rng = random.Random(seed)
    train_messages, train_labels = [], []
    test_messages, test_labels = [], []

    for label in sorted(set(labels)):
        group = [m for m, l in zip(messages, labels) if l == label]
        rng.shuffle(group)
        test_size = round(len(group) * test_ratio)

        test_messages += group[:test_size]
        test_labels += [label] * test_size
        train_messages += group[test_size:]
        train_labels += [label] * (len(group) - test_size)

    return train_messages, train_labels, test_messages, test_labels
