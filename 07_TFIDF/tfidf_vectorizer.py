from sklearn.feature_extraction.text import TfidfVectorizer
def create_tfidf_vectorizer():
    vectorizer = TfidfVectorizer()
    return vectorizer

def create_unigram_tfidf():
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 1)
    )
    return vectorizer

def create_bigram_tfidf():
    vectorizer = TfidfVectorizer(
        ngram_range=(2, 2)
    )
    return vectorizer

def create_combined_tfidf():
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )
    return vectorizer

def create_filtered_tfidf():
    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.90
    )
    return vectorizer