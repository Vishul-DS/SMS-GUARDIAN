import matplotlib.pyplot as plt
import seaborn as sns
def plot_model_comparison(results_df):
    plt.figure(figsize=(14, 7))
    sns.barplot(
        data=results_df,
        x='Model',
        y='F1_Score'
    )
    plt.xticks(rotation=75)
    plt.title('Machine Learning Model Comparison')
    plt.tight_layout()
    plt.show()

def plot_metric_comparison(results_df):
    metrics = [
        'Accuracy',
        'Precision',
        'Recall',
        'F1_Score'
    ]
    results_melted = results_df.melt(
        id_vars='Model',
        value_vars=metrics,
        var_name='Metric',
        value_name='Score'
    )
    plt.figure(figsize=(15, 8))
    sns.barplot(
        data=results_melted,
        x='Model',
        y='Score',
        hue='Metric'
    )
    plt.xticks(rotation=75)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.show()