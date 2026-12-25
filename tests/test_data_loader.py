"""Tests for loading, cleaning and splitting the dataset."""

from data_loader import load_messages, remove_duplicates, split_data


def test_load_messages_reads_labels_and_text(tmp_path):
    file = tmp_path / "sample.tsv"
    file.write_text("ham\tHello there\nspam\tWin a prize\n", encoding="utf-8")

    messages, labels = load_messages(file)

    assert messages == ["Hello there", "Win a prize"]
    assert labels == ["ham", "spam"]


def test_remove_duplicates_ignores_case_and_spaces():
    messages, labels = remove_duplicates(
        ["Free prize", "FREE   prize", "Hello"], ["spam", "spam", "ham"]
    )

    assert messages == ["Free prize", "Hello"]
    assert labels == ["spam", "ham"]


def test_split_data_keeps_label_ratio_without_overlap():
    messages = [f"message {i}" for i in range(100)]
    labels = ["spam"] * 20 + ["ham"] * 80

    train_messages, train_labels, test_messages, test_labels = split_data(messages, labels)

    assert train_labels.count("spam") == 16
    assert test_labels.count("spam") == 4
    assert set(train_messages).isdisjoint(test_messages)
