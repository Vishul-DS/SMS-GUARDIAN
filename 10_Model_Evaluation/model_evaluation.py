import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
# 2. DEFINE PROJECT PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
PREDICTIONS_FILE = os.path.join(
    OUTPUT_FOLDER,
    "all_model_predictions.csv"
)
CONFUSION_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "confusion_matrices"
)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CONFUSION_FOLDER, exist_ok=True)

#  3. DEFINE MODEL NAMES AND PREDICTION COLUMNS

MODEL_COLUMNS = {
    "BoW Naive Bayes": "bow_nb_predictions",
    "BoW Logistic Regression": "bow_lr_predictions",
    "BoW Decision Tree": "bow_dt_predictions",
    "BoW Random Forest": "bow_rf_predictions",
    "BoW SVM": "bow_svm_predictions",

    "TF-IDF Naive Bayes": "tfidf_nb_predictions",
    "TF-IDF Logistic Regression": "tfidf_lr_predictions",
    "TF-IDF Decision Tree": "tfidf_dt_predictions",
    "TF-IDF Random Forest": "tfidf_rf_predictions",
    "TF-IDF SVM": "tfidf_svm_predictions",

    "CBOW Logistic Regression": "cbow_lr_predictions",
    "CBOW Random Forest": "cbow_rf_predictions",

    "Skip-gram Logistic Regression": "skipgram_lr_predictions",
    "Skip-gram Random Forest": "skipgram_rf_predictions"

}
#  4. LOAD MODEL PREDICTIONS

def load_predictions():
    if not os.path.exists(PREDICTIONS_FILE):
        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_FILE}"
        )
    predictions_df = pd.read_csv(PREDICTIONS_FILE)
    required_columns = [
        "Actual",
        "Message"
    ] + list(MODEL_COLUMNS.values())
    missing_columns = [
        column
        for column in required_columns
        if column not in predictions_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing columns in predictions file: {missing_columns}"
        )
    if predictions_df.empty:
        raise ValueError("Predictions file is empty.")
    if predictions_df["Actual"].isna().any():
        raise ValueError("Actual column contains missing values.")
    if not set(predictions_df["Actual"].unique()).issubset({0, 1}):
        raise ValueError("Actual labels must contain only 0 and 1.")
    for column in MODEL_COLUMNS.values():
        if predictions_df[column].isna().any():
            raise ValueError(
                f"Missing predictions found in {column}"
            )
        if not set(predictions_df[column].unique()).issubset({0, 1}):
            raise ValueError(
                f"Invalid prediction labels found in {column}"
            )
    print("Predictions loaded successfully!")
    return predictions_df
#  5. CALCULATE MODEL EVALUATION METRICS

def calculate_evaluation_metrics(predictions_df):
    y_true = predictions_df["Actual"].to_numpy()
    evaluation_results = []
    for model_name, prediction_column in MODEL_COLUMNS.items():
        y_pred = predictions_df[prediction_column].to_numpy()
        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()
        evaluation_results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(
                y_true,
                y_pred
            ),
            "Precision": precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),
            "F1_Score": f1_score(
                y_true,
                y_pred,
                zero_division=0
            ),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Total_Errors": fp + fn
        })
    evaluation_df = pd.DataFrame(evaluation_results)
    evaluation_df = evaluation_df.sort_values(
        by="F1_Score",
        ascending=False
    )
    evaluation_df.to_csv(
        os.path.join(
            OUTPUT_FOLDER,
            "detailed_model_evaluation.csv"
        ),
        index=False
    )
    print("Detailed evaluation metrics saved!")
    return evaluation_df
#  6. IDENTIFY FALSE POSITIVES AND FALSE NEGATIVES
def identify_errors(predictions_df):
    error_records = []
    for model_name, prediction_column in MODEL_COLUMNS.items():
        for index, row in predictions_df.iterrows():
            actual = int(row["Actual"])
            predicted = int(row[prediction_column])
            if actual != predicted:
                if actual == 0 and predicted == 1:
                    error_type = "False Positive"
                else:
                    error_type = "False Negative"
                error_records.append({
                    "Model": model_name,
                    "Message": row["Message"],
                    "Actual": actual,
                    "Predicted": predicted,
                    "Error_Type": error_type
                })
    error_df = pd.DataFrame(
        error_records,
        columns=[
            "Model",
            "Message",
            "Actual",
            "Predicted",
            "Error_Type"
        ]
    )
    false_positives = error_df[
        error_df["Error_Type"] == "False Positive"
    ].copy()
    false_negatives = error_df[
        error_df["Error_Type"] == "False Negative"
    ].copy()
    false_positives.to_csv(
        os.path.join(
            OUTPUT_FOLDER,
            "false_positives.csv"
        ),
        index=False
    )
    false_negatives.to_csv(
        os.path.join(
            OUTPUT_FOLDER,
            "false_negatives.csv"
        ),
        index=False
    )
    print("False Positives and False Negatives saved!")
    return error_df, false_positives, false_negatives
# 7. GENERATE CONFUSION MATRICES

def generate_confusion_matrices(predictions_df):
    y_true = predictions_df["Actual"].to_numpy()
    for model_name, prediction_column in MODEL_COLUMNS.items():
        y_pred = predictions_df[prediction_column].to_numpy()
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )
        display_plot = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Ham", "Spam"]
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        display_plot.plot(
            ax=ax,
            cmap="Blues",
            values_format="d"
        )
        ax.set_title(model_name)
        fig.tight_layout()
        safe_name = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )
        file_path = os.path.join(
            CONFUSION_FOLDER,
            f"{safe_name}_confusion_matrix.png"
        )
        fig.savefig(file_path)
        plt.close(fig)
    print("All 14 confusion matrices saved!")
# 8. MAIN EXECUTION FUNCTION

def run_model_evaluation():
    print("\n====================================")
    print("SMS-GUARDIAN MODEL EVALUATION")
    print("====================================")
    # Load predictions
    predictions_df = load_predictions()
    # Calculate evaluation metrics
    evaluation_df = calculate_evaluation_metrics(
        predictions_df
    )
    # Identify classification errors
    error_df, false_positives, false_negatives = identify_errors(
        predictions_df
    )
    # Generate confusion matrices
    generate_confusion_matrices(
        predictions_df
    )
    # Display evaluation summary
    print("\n========== MODEL EVALUATION RESULTS ==========")
    print("\nModel Evaluation:")
    print(evaluation_df.to_string(index=False))
    print("\nTotal False Positives:", len(false_positives))
    print("Total False Negatives:", len(false_negatives))
    print("Total Misclassifications:", len(error_df))
    print("\n====================================")
    print("MODEL EVALUATION COMPLETED!")
    print("====================================")
# 9. EXECUTE THE PROGRAM

if __name__ == "__main__":

    run_model_evaluation()