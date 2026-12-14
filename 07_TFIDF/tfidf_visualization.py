import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_tfidf_comparison(df):
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=df,
        x='Method',
        y='Features'
    )
    plt.xticks(rotation=45)
    plt.title('TF-IDF Feature Comparison')
    plt.tight_layout()
    plt.show()

def plot_top_tfidf_words(vectorizer, matrix, top_n=20):
    feature_names = vectorizer.get_feature_names_out()
    mean_scores = matrix.mean(axis=0).A1
    word_scores = pd.DataFrame({
        'Word': feature_names,
        'TF-IDF Score': mean_scores
    })
    word_scores = word_scores.sort_values(
        by='TF-IDF Score',
        ascending=False
    ).head(top_n)

    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=word_scores,
        x='TF-IDF Score',
        y='Word'
    )
    plt.title('Top TF-IDF Words')
    plt.tight_layout()
    plt.show()
    return word_scores