#  Reusable BoW vectorization functions

from sklearn.feature_extraction.text import CountVectorizer
# 1. Frequency BoW

def create_frequency_bow(
    max_features=None,
    ngram_range=(1, 1)
):
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range
    )
    return vectorizer

# 2. Binary BoW

def create_binary_bow(
    max_features=None,
    ngram_range=(1, 1)
):
    vectorizer = CountVectorizer(
        binary=True,
        max_features=max_features,
        ngram_range=ngram_range
    )
    return vectorizer

# 3. Filtered BoW

def create_filtered_bow(
    min_df=2,
    max_df=0.90,
    max_features=3000
):
    vectorizer = CountVectorizer(
        min_df=min_df,
        max_df=max_df,
        max_features=max_features
    )
    return vectorizer

# 4. Fit and transform text

def vectorize_text(vectorizer, text_data):
    matrix = vectorizer.fit_transform(text_data)
    return matrix