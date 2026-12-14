# SMS GUARDIAN - NLP VISUALIZATIONS
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# 1. Top Word Frequency

def plot_word_frequency(data, word_column, count_column):
    top_data = data.head(20)
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=top_data,
        x=count_column,
        y=word_column
    )
    plt.title("Top 20 Word Frequencies")
    plt.xlabel("Frequency")
    plt.ylabel("Words")
    plt.tight_layout()
    plt.show()

# 2. Class-wise Word Frequency

def plot_class_word_frequency(data, title):
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=data,
        x='frequency',
        y='word'
    )
    plt.title(title)
    plt.xlabel("Frequency")
    plt.ylabel("Words")
    plt.tight_layout()
    plt.show()

# 3. N-gram Frequency

def plot_ngram_frequency(data, ngram_column, title):
    top_data = data.head(20)
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=top_data,
        x='frequency',
        y=ngram_column
    )
    plt.title(title)
    plt.xlabel("Frequency")
    plt.ylabel("N-grams")
    plt.tight_layout()
    plt.show()

# 4. TF-IDF Comparison

def plot_tfidf_comparison(data, title):
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=data.head(20),
        x='score',
        y='word'
    )
    plt.title(title)
    plt.xlabel("Average TF-IDF Score")
    plt.ylabel("Words")
    plt.tight_layout()
    plt.show()