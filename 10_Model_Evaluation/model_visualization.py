# 1. IMPORT LIBRARIES

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 2. DEFINE PROJECT PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
VISUALIZATION_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "visualizations"
)
EVALUATION_FILE = os.path.join(
    OUTPUT_FOLDER,
    "detailed_model_evaluation.csv"
)
ROC_FILE = os.path.join(
    OUTPUT_FOLDER,
    "roc_auc_comparison.csv"
)
PR_FILE = os.path.join(
    OUTPUT_FOLDER,
    "precision_recall_comparison.csv"
)
os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)

# 3. LOAD EVALUATION RESULTS
def load_evaluation_data():
    if not os.path.exists(EVALUATION_FILE):
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_FILE}"
        )
    evaluation_df = pd.read_csv(EVALUATION_FILE)
    if evaluation_df.empty:
        raise ValueError("Evaluation file is empty.")
    print("Evaluation data loaded successfully!")
    return evaluation_df
# 4. MODEL ACCURACY COMPARISON

def plot_accuracy_comparison(evaluation_df):
    data = evaluation_df.sort_values(
        by="Accuracy",
        ascending=True
    )
    plt.figure(figsize=(12, 8))

    plt.barh(
        data["Model"],
        data["Accuracy"]
    )
    plt.xlabel("Accuracy")
    plt.ylabel("Models")
    plt.title("Accuracy Comparison of 14 ML Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "accuracy_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 5. MODEL PRECISION COMPARISON
def plot_precision_comparison(evaluation_df):
    data = evaluation_df.sort_values(
        by="Precision",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["Precision"]
    )
    plt.xlabel("Precision")
    plt.ylabel("Models")
    plt.title("Precision Comparison of 14 ML Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "precision_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 6. MODEL RECALL COMPARISON

def plot_recall_comparison(evaluation_df):
    data = evaluation_df.sort_values(
        by="Recall",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["Recall"]
    )
    plt.xlabel("Recall")
    plt.ylabel("Models")
    plt.title("Recall Comparison of 14 ML Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "recall_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 7. MODEL F1-SCORE COMPARISON

def plot_f1_comparison(evaluation_df):
    data = evaluation_df.sort_values(
        by="F1_Score",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["F1_Score"]
    )
    plt.xlabel("F1 Score")
    plt.ylabel("Models")
    plt.title("F1-Score Comparison of 14 ML Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "f1_score_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 8. COMBINED MODEL METRICS COMPARISON

def plot_combined_metrics(evaluation_df):
    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score"
    ]
    melted_df = evaluation_df.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )
    plt.figure(figsize=(16, 9))
    sns.barplot(
        data=melted_df,
        x="Model",
        y="Score",
        hue="Metric"
    )
    plt.title("Combined Performance Metrics of 14 Models")
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.xticks(
        rotation=65,
        ha="right"
    )
    plt.ylim(0, 1)
    plt.legend(title="Evaluation Metrics")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "combined_metrics_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 9. TOTAL CLASSIFICATION ERRORS

def plot_total_errors(evaluation_df):
    data = evaluation_df.sort_values(
        by="Total_Errors",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["Total_Errors"]
    )
    plt.xlabel("Number of Errors")
    plt.ylabel("Models")
    plt.title("Total Classification Errors Across Models")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "total_errors_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 10. FALSE POSITIVE VS FALSE NEGATIVE COMPARISON

def plot_fp_fn_comparison(evaluation_df):
    data = evaluation_df.sort_values(
        by="Total_Errors",
        ascending=True
    )
    plt.figure(figsize=(14, 8))
    x = range(len(data))
    plt.bar(
        x,
        data["FP"],
        label="False Positives"
    )
    plt.bar(
        x,
        data["FN"],
        bottom=data["FP"],
        label="False Negatives"
    )
    plt.xticks(
        x,
        data["Model"],
        rotation=65,
        ha="right"
    )
    plt.xlabel("Models")
    plt.ylabel("Number of Errors")
    plt.title("False Positives and False Negatives by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "false_positive_negative_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 11. ROC-AUC COMPARISON

def plot_roc_auc():
    if not os.path.exists(ROC_FILE):
        print("ROC-AUC file not found. Skipping visualization.")
        return
    roc_df = pd.read_csv(ROC_FILE)
    if not {"Model", "ROC_AUC"}.issubset(roc_df.columns):
        raise ValueError("ROC-AUC file has unexpected columns.")
    data = roc_df.sort_values(
        by="ROC_AUC",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["ROC_AUC"]
    )
    plt.xlabel("ROC-AUC Score")
    plt.ylabel("Models")
    plt.title("ROC-AUC Comparison of 14 Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "roc_auc_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 12. PRECISION-RECALL COMPARISON

def plot_precision_recall():
    if not os.path.exists(PR_FILE):
        print("Precision-Recall file not found. Skipping visualization.")
        return
    pr_df = pd.read_csv(PR_FILE)
    if not {
        "Model",
        "Average_Precision"
    }.issubset(pr_df.columns):
        raise ValueError(
            "Precision-Recall file has unexpected columns."
        )
    data = pr_df.sort_values(
        by="Average_Precision",
        ascending=True
    )
    plt.figure(figsize=(12, 8))
    plt.barh(
        data["Model"],
        data["Average_Precision"]
    )
    plt.xlabel("Average Precision")
    plt.ylabel("Models")
    plt.title("Average Precision Comparison of 14 Models")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            VISUALIZATION_FOLDER,
            "average_precision_comparison.png"
        ),
        dpi=300
    )
    plt.show()
    plt.close()

# 13. MAIN VISUALIZATION FUNCTION

def generate_all_visualizations():
    print("\n======================================")
    print("SMS-GUARDIAN MODEL VISUALIZATIONS")
    print("======================================")
    evaluation_df = load_evaluation_data()
    plot_accuracy_comparison(evaluation_df)
    plot_precision_comparison(evaluation_df)
    plot_recall_comparison(evaluation_df)
    plot_f1_comparison(evaluation_df)
    plot_combined_metrics(evaluation_df)
    plot_total_errors(evaluation_df)
    plot_fp_fn_comparison(evaluation_df)
    plot_roc_auc()
    plot_precision_recall()
    print("\nAll visualizations generated successfully!")
    print("\nSaved location:")
    print(VISUALIZATION_FOLDER)

# 14. EXECUTE PROGRAM

if __name__ == "__main__":
    generate_all_visualizations()