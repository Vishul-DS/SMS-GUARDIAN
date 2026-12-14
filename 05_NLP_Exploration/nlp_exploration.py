# SMS GUARDIAN - NLP EXPLORATION FUNCTIONS
# Reusable NLP analysis functions

import re
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer

# 1. Extract words

def extract_words(text):
    return re.findall(
        r'\b[a-zA-Z]+\b',
        str(text).lower()
    )

# 2. Calculate word frequency

def calculate_word_frequency(messages, stop_words=None):
    frequency = Counter()
    for message in messages:
        words = extract_words(message)
        if stop_words is not None:
            words = [
                word for word in words
                if word not in stop_words
            ]
        frequency.update(words)
    return frequency

# 3. Get N-gram frequency

def calculate_ngram_frequency(
    messages,
    ngram_range=(1, 1),
    stop_words=None
):
    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words
    )

    matrix = vectorizer.fit_transform(messages)
    features = vectorizer.get_feature_names_out()
    counts = matrix.sum(axis=0).A1
    return sorted(
        zip(features, counts),
        key=lambda item: item[1],
        reverse=True
    )

# 4. Calculate vocabulary size

def calculate_vocabulary_size(messages):
    vocabulary = set()
    for message in messages:
        words = extract_words(message)
        vocabulary.update(words)
    return len(vocabulary)