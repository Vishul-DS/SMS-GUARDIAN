# SMS GUARDIAN - DATA VISUALIZATION FUNCTIONS
# Purpose: Reusable visualization functions for EDA
import matplotlib.pyplot as plt
import seaborn as sns
# Set default visualization style
sns.set_theme(style="whitegrid")
# 1. Plot class distribution
def plot_class_distribution(df):
    plt.figure(figsize=(7, 5))
    sns.countplot(
        data=df,
        x='label',
        hue='label',
        palette='viridis',
        legend=False
    )
    plt.title("SMS Class Distribution")
    plt.xlabel("Message Type")
    plt.ylabel("Number of Messages")
    plt.tight_layout()
    plt.show()
# 2. Plot class percentage
def plot_class_percentage(df):
    label_counts = df['label'].value_counts()
    plt.figure(figsize=(7, 7))
    plt.pie(
        label_counts,
        labels=label_counts.index,
        autopct='%1.2f%%',
        startangle=90
    )
    plt.title("Ham vs Spam Percentage")
    plt.tight_layout()
    plt.show()
# 3. Plot message length distribution
def plot_message_length(df):
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x='char_count',
        hue='label',
        bins=40,
        kde=True
    )
    plt.title("Message Character Length Distribution")
    plt.xlabel("Number of Characters")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
# 4. Plot word count distribution
def plot_word_count(df):
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x='word_count',
        hue='label',
        bins=40,
        kde=True
    )
    plt.title("Message Word Count Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
# 5. Plot message length comparison
def plot_length_comparison(df):
    plt.figure(figsize=(7, 5))
    sns.boxplot(
        data=df,
        x='label',
        y='char_count',
        hue='label',
        palette='Set2',
        legend=False
    )
    plt.title("Message Length: Ham vs Spam")
    plt.xlabel("Message Type")
    plt.ylabel("Character Count")
    plt.tight_layout()
    plt.show()
# 6. Plot word count comparison
def plot_word_comparison(df):
    plt.figure(figsize=(7, 5))
    sns.boxplot(
        data=df,
        x='label',
        y='word_count',
        hue='label',
        palette='Set2',
        legend=False
    )
    plt.title("Word Count: Ham vs Spam")
    plt.xlabel("Message Type")
    plt.ylabel("Word Count")
    plt.tight_layout()
    plt.show()
# 7. Plot feature comparison
def plot_feature_comparison(df, feature):
    feature_data = df.groupby('label')[feature].mean()
    plt.figure(figsize=(7, 5))
    feature_data.plot(kind='bar')
    plt.title(f"{feature} Comparison: Ham vs Spam")
    plt.xlabel("Message Type")
    plt.ylabel("Average Value")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()