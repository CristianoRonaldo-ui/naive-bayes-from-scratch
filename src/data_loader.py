"""Load the SMS Spam Collection dataset from a TSV file."""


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


if __name__ == "__main__":
    messages, labels = load_messages("data/sms.tsv")
    print("Before:", len(messages))

    messages, labels = remove_duplicates(messages, labels)
    print("After:", len(messages))
    print("Ham:", labels.count("ham"))
    print("Spam:", labels.count("spam"))
