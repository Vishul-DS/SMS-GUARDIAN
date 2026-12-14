import matplotlib.pyplot as plt
def plot_word_embeddings(embedding_df):
    plt.figure(figsize=(14, 9))
    plt.scatter(
        embedding_df['x'],
        embedding_df['y']
    )
    for i, row in embedding_df.iterrows():
        plt.annotate(
            row['word'],
            (row['x'], row['y'])
        )
    plt.title('Word2Vec Embeddings using PCA')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.grid()
    plt.tight_layout()
    plt.show()