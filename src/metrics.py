"""Evaluation metrics for binary classification."""


def confusion_counts(actual, predicted, positive="spam"):
    """Return (tp, fp, fn, tn) for the positive label."""
    tp = fp = fn = tn = 0

    for a, p in zip(actual, predicted):
        if p == positive and a == positive:
            tp += 1
        elif p == positive:
            fp += 1
        elif a == positive:
            fn += 1
        else:
            tn += 1

    return tp, fp, fn, tn


def evaluate(actual, predicted, positive="spam"):
    """Return accuracy, precision, recall and F1 as a dictionary."""
    tp, fp, fn, tn = confusion_counts(actual, predicted, positive)

    accuracy = (tp + tn) / (tp + fp + fn + tn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    actual = ["spam", "spam", "spam", "spam", "ham", "ham", "ham", "ham", "ham", "ham"]
    predicted = ["spam", "spam", "spam", "ham", "spam", "ham", "ham", "ham", "ham", "ham"]

    print("tp, fp, fn, tn:", confusion_counts(actual, predicted))
    print(evaluate(actual, predicted))
