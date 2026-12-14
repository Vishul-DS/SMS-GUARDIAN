#  HYPERPARAMETER VISUALIZATION
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
# CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "visualizations"
PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)
# 1. LOAD RESULTS

def load_tuning_results():
    file_path = OUTPUT_DIR / "tuning_results.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )
    return pd.read_csv(file_path)

def load_model_comparison():
    file_path = OUTPUT_DIR / "tuned_model_comparison.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    return pd.read_csv(file_path)
# 2. GENERIC BAR PLOT

def create_bar_plot(
    df,
    x_column,
    y_column,
    title,
    ylabel,
    filename
):
    if df.empty:
        raise ValueError("Cannot plot an empty DataFrame.")
    plot_df = df.sort_values(
        by=y_column,
        ascending=False
    )
    plt.figure(figsize=(14, 7))
    plt.bar(
        plot_df[x_column],
        plot_df[y_column]
    )
    plt.title(title, fontsize=15)
    plt.xlabel("Models")
    plt.ylabel(ylabel)
    plt.xticks(
        rotation=70,
        ha="right"
    )
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

# 3. CROSS-VALIDATION F1 COMPARISON

def plot_cross_validation_f1():

    df = pd.read_csv(OUTPUT_DIR / "tuning_results.csv")

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=df,
        x="Best_CV_F1_Score",
        y="Model"
    )

    plt.title("Cross-Validation F1-Score Comparison")
    plt.xlabel("Best CV F1-Score")
    plt.ylabel("Model")
    plt.xlim(0, 1)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cross_validation_f1_comparison.png",
        dpi=300
    )

    plt.show()
# 4. ACCURACY COMPARISON

def plot_accuracy():
    df = load_model_comparison()
    create_bar_plot(
        df,
        "Model",
        "Accuracy",
        "Tuned Models - Accuracy Comparison",
        "Accuracy",
        "accuracy_comparison.png"
    )
# 5. PRECISION COMPARISON

def plot_precision():
    df = load_model_comparison()
    create_bar_plot(
        df,
        "Model",
        "Precision",
        "Tuned Models - Precision Comparison",
        "Precision",
        "precision_comparison.png"
    )
# 6. RECALL COMPARISON

def plot_recall():
    df = load_model_comparison()
    create_bar_plot(
        df,
        "Model",
        "Recall",
        "Tuned Models - Recall Comparison",
        "Recall",
        "recall_comparison.png"
    )
# 7. F1-SCORE COMPARISON

def plot_f1_score():
    df = load_model_comparison()
    create_bar_plot(
        df,
        "Model",
        "F1_Score",
        "Tuned Models - F1-Score Comparison",
        "F1-Score",
        "f1_score_comparison.png"
    )
# 8. FALSE POSITIVE VS FALSE NEGATIVE

def plot_false_positives_negatives():
    df = load_model_comparison()
    plot_df = df.sort_values(
        by="FN",
        ascending=True
    )
    plt.figure(figsize=(14, 7))
    x = range(len(plot_df))
    width = 0.35
    plt.bar(
        [i - width / 2 for i in x],
        plot_df["FP"],
        width,
        label="False Positives"
    )
    plt.bar(
        [i + width / 2 for i in x],
        plot_df["FN"],
        width,
        label="False Negatives"
    )
    plt.title(
        "False Positives vs False Negatives",
        fontsize=15
    )
    plt.xlabel("Models")
    plt.ylabel("Number of Errors")
    plt.xticks(
        list(x),
        plot_df["Model"],
        rotation=70,
        ha="right"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "false_positives_vs_false_negatives.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

# 9. TOTAL ERRORS COMPARISON

def plot_total_errors():
    df = load_model_comparison()
    create_bar_plot(
        df,
        "Model",
        "Total_Errors",
        "Total Classification Errors",
        "Total Errors",
        "total_errors_comparison.png"
    )
# 10. GENERATE ALL VISUALIZATIONS

def generate_all_visualizations():
    print("Generating hyperparameter tuning visualizations...")
    plot_cross_validation_f1()
    plot_accuracy()
    plot_precision()
    plot_recall()
    plot_f1_score()
    plot_false_positives_negatives()
    plot_total_errors()
    print("\nAll visualizations generated successfully!")
    print("Saved location:", PLOT_DIR)
# MAIN EXECUTION

if __name__ == "__main__":

    generate_all_visualizations()
