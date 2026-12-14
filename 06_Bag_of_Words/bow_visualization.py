# Visualize BoW experiments

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')

# 1. Compare vocabulary sizes

def plot_bow_comparison(data):
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=data,
        x='Technique',
        y='Features'
    )
    plt.title('BoW Feature Comparison')
    plt.xlabel('BoW Technique')
    plt.ylabel('Number of Features')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


# 2. Plot feature frequency

def plot_top_features(data):
    top_data = data.head(20)
    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=top_data,
        x='frequency',
        y='word'
    )
    plt.title('Top 20 BoW Features')
    plt.xlabel('Frequency')
    plt.ylabel('Word')
    plt.tight_layout()
    plt.show()