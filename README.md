# Naive Bayes From Scratch

A Multinomial Naive Bayes spam classifier written in pure Python. The algorithm uses only the standard library, and its predictions match scikit-learn on every message in the test set.

## Results

Trained on 4,128 SMS messages and tested on 1,031 unseen messages:

| Metric | Score |
|---|---|
| Accuracy | 0.9864 |
| Precision | 0.9597 |
| Recall | 0.9297 |
| F1 | 0.9444 |

The model caught 119 of 128 spam messages and wrongly flagged 5 of 903 normal messages.

**Check against scikit-learn:** using the same tokenizer, data split and smoothing, `MultinomialNB` gives the same prediction for all 1,031 test messages.

## How it works

1. **Tokenize:** turn each message into lowercase words and numbers.
2. **Train:** count how often each word appears in spam and in ham.
3. **Score:** add the log prior of a label to the log probability of each word in the message.
4. **Predict:** choose the label with the highest score.

Two details make it work in practice:

- **Laplace smoothing** adds 1 to every word count, so one unseen word cannot turn a whole score into zero.
- **Log probabilities** replace multiplication with addition, so long messages do not underflow to zero.

## Usage

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt

# Train and evaluate
python src/cli.py

# Classify one message
python src/cli.py --message "Congratulations! You won a free prize, call now"
# Prediction: spam

# Compare with scikit-learn
python src/compare_sklearn.py

# Run the tests
python -m pytest
```

`scikit-learn` is needed only for the comparison script, and `pytest` only for the tests.

## Project structure

```
src/
  data_loader.py      load, remove duplicates, stratified split
  tokenizer.py        text to words
  naive_bayes.py      the classifier
  metrics.py          accuracy, precision, recall, F1
  cli.py              command-line interface
  compare_sklearn.py  check against scikit-learn
tests/                10 pytest tests
data/sms.tsv          dataset
```

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida and Hidalgo): 5,574 messages, or 5,159 after removing duplicates. Duplicates are removed before splitting, so no message appears in both training and test sets.

## What I learned

- Naive Bayes training is just counting words, yet it reaches an F1 of 0.94.
- Without smoothing, a single unseen word gives a label a probability of zero.
- Only about 12% of messages are spam, so accuracy alone is misleading. Precision and recall show the real mistakes.
- Working out a small example by hand first gave me trustworthy expected values for my tests.
