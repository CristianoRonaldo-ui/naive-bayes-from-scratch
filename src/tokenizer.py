"""Turn raw text into a list of words."""

import re


def tokenize(text):
    """Return the lowercase words and numbers found in the text."""
    return re.findall(r"[a-z0-9]+", text.lower())


if __name__ == "__main__":
    print(tokenize("FREE entry!! Win a prize, call 87121 NOW"))
    print(tokenize("Ok lar... Joking wif u oni..."))
    print(tokenize("...!!!"))
