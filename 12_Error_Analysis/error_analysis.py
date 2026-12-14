"""
SMS-GUARDIAN
Advanced Error Analysis Module

This module provides reusable functions for:
1. Identifying incorrect predictions.
2. Separating false positives and false negatives.
3. Comparing errors across models.
4. Finding commonly misclassified messages.
5. Analyzing difficult message patterns.
"""
import pandas as pd
import numpy as np

# 1. IDENTIFY MODEL ERRORS

def identify_errors(predictions_df, prediction_column):
    """
    Identify incorrect predictions made by a model.
    Parameters:
        predictions_df: DataFrame containing Actual,
                        Message and prediction columns.
        prediction_column: Name of the model prediction column.
    Returns:
        DataFrame containing incorrect predictions.
    """
    required_columns = ["Actual", "Message", prediction_column]
    for column in required_columns:
        if column not in predictions_df.columns:
            raise ValueError(f"Missing required column: {column}")
    errors_df = pd.DataFrame({
        "Actual": predictions_df["Actual"],
        "Message": predictions_df["Message"],
        "Predicted": predictions_df[prediction_column]
    })

    errors_df["Error"] = (
        errors_df["Actual"] != errors_df["Predicted"]
    )
    errors_df = errors_df[
        errors_df["Error"]
    ].copy()

    return errors_df.reset_index(drop=True)
# 2. SEPARATE FALSE POSITIVES AND FALSE NEGATIVES

def separate_errors(errors_df):
    """
    Separate incorrect predictions into:
    False Positives:
        Actual = 0, Predicted = 1
    False Negatives:
        Actual = 1, Predicted = 0
    Returns:
        false_positives, false_negatives
    """
    false_positives = errors_df[
        (errors_df["Actual"] == 0) &
        (errors_df["Predicted"] == 1)
    ].copy()
    false_negatives = errors_df[
        (errors_df["Actual"] == 1) &
        (errors_df["Predicted"] == 0)
    ].copy()
    return false_positives, false_negatives
# 3. CALCULATE ERRORS FOR MULTIPLE MODELS

def calculate_model_errors(predictions_df):
    """
    Calculate false positives, false negatives,
    and total errors for every model.
    Returns:
        DataFrame containing error statistics.
    """
    prediction_columns = [
        column for column in predictions_df.columns
        if column not in ["Actual", "Message"]
    ]
    results = []
    for model in prediction_columns:
        actual = predictions_df["Actual"]
        predicted = predictions_df[model]
        false_positives = (
            (actual == 0) & (predicted == 1)
        ).sum()
        false_negatives = (
            (actual == 1) & (predicted == 0)
        ).sum()
        total_errors = false_positives + false_negatives
        results.append({
            "Model": model,
            "False_Positives": int(false_positives),
            "False_Negatives": int(false_negatives),
            "Total_Errors": int(total_errors)
        })
    return pd.DataFrame(results)
# 4. FIND COMMONLY MISCLASSIFIED MESSAGES

def find_common_misclassified_messages(
    original_predictions,
    tuned_predictions
):
    """
    Find messages misclassified by at least one
    original or tuned model.
    Returns:
        DataFrame sorted by number of models
        that misclassified each message.
    """
    if len(original_predictions) != len(tuned_predictions):
        raise ValueError("Prediction datasets have different sizes.")
    if not original_predictions["Actual"].reset_index(drop=True).equals(
        tuned_predictions["Actual"].reset_index(drop=True)
    ):
        raise ValueError("Actual labels do not match.")
    original_messages = (
        original_predictions["Message"]
        .fillna("")
        .reset_index(drop=True)
    )
    tuned_messages = (
        tuned_predictions["Message"]
        .fillna("")
        .reset_index(drop=True)
    )
    if not original_messages.equals(tuned_messages):
        raise ValueError("Message records do not match.")
    original_columns = [
        col for col in original_predictions.columns
        if col not in ["Actual", "Message"]
    ]
    tuned_columns = [
        col for col in tuned_predictions.columns
        if col not in ["Actual", "Message"]
    ]
    original_errors = original_predictions[
        original_columns
    ].ne(
        original_predictions["Actual"],
        axis=0
    )
    tuned_errors = tuned_predictions[
        tuned_columns
    ].ne(
        tuned_predictions["Actual"],
        axis=0
    )
    common_messages = pd.DataFrame({
        "Actual": original_predictions["Actual"].to_numpy(),
        "Message": original_messages.to_numpy()
    })
    common_messages["Models_Misclassified"] = (
        original_errors.sum(axis=1).to_numpy() +
        tuned_errors.sum(axis=1).to_numpy()
    )
    common_messages = common_messages[
        common_messages["Models_Misclassified"] > 0
    ]
    return common_messages.sort_values(
        by="Models_Misclassified",
        ascending=False
    ).reset_index(drop=True)

# 5. ANALYZE MESSAGE PATTERNS

def analyze_message_patterns(common_messages):
    """
    Analyze message length and word count
    for commonly misclassified messages.
    Returns:
        Detailed message analysis DataFrame.
    """
    analysis_df = common_messages.copy()
    analysis_df["Message"] = (
        analysis_df["Message"].fillna("").astype(str)
    )
    analysis_df["Message_Length"] = (
        analysis_df["Message"].str.len()
    )
    analysis_df["Word_Count"] = (
        analysis_df["Message"].str.split().str.len()
    )
    analysis_df["Message_Type"] = (
        analysis_df["Actual"].map({
            0: "Ham",
            1: "Spam"
        })
    )
    return analysis_df
# 6. COMPARE ORIGINAL AND TUNED MODEL ERRORS

def compare_original_tuned_errors(
    original_predictions,
    tuned_predictions
):
    """
    Compare total prediction errors for corresponding
    original and tuned models.
    Returns:
        DataFrame containing original errors,
        tuned errors and error changes.
    """
    original_results = calculate_model_errors(
        original_predictions
    )
    tuned_results = calculate_model_errors(
        tuned_predictions
    )
    original_name_mapping = {
        "bow_nb_predictions": "BoW Naive Bayes",
        "bow_lr_predictions": "BoW Logistic Regression",
        "bow_dt_predictions": "BoW Decision Tree",
        "bow_rf_predictions": "BoW Random Forest",
        "bow_svm_predictions": "BoW SVM",
        "tfidf_nb_predictions": "TF-IDF Naive Bayes",
        "tfidf_lr_predictions": "TF-IDF Logistic Regression",
        "tfidf_dt_predictions": "TF-IDF Decision Tree",
        "tfidf_rf_predictions": "TF-IDF Random Forest",
        "tfidf_svm_predictions": "TF-IDF SVM",
        "cbow_lr_predictions": "CBOW Logistic Regression",
        "cbow_rf_predictions": "CBOW Random Forest",
        "skipgram_lr_predictions": "Skip-gram Logistic Regression",
        "skipgram_rf_predictions": "Skip-gram Random Forest"
    }
    tuned_name_mapping = {
        "bow_naive_bayes": "BoW Naive Bayes",
        "bow_logistic_regression": "BoW Logistic Regression",
        "bow_decision_tree": "BoW Decision Tree",
        "bow_random_forest": "BoW Random Forest",
        "bow_svm": "BoW SVM",
        "tf_idf_naive_bayes": "TF-IDF Naive Bayes",
        "tf_idf_logistic_regression": "TF-IDF Logistic Regression",
        "tf_idf_decision_tree": "TF-IDF Decision Tree",
        "tf_idf_random_forest": "TF-IDF Random Forest",
        "tf_idf_svm": "TF-IDF SVM",
        "cbow_logistic_regression": "CBOW Logistic Regression",
        "cbow_random_forest": "CBOW Random Forest",
        "skip_gram_logistic_regression": "Skip-gram Logistic Regression",
        "skip_gram_random_forest": "Skip-gram Random Forest"
    }
    original_lookup = original_results.set_index("Model")
    tuned_lookup = tuned_results.set_index("Model")
    comparison_rows = []
    for original_column, model_name in original_name_mapping.items():

        tuned_column = next(
            (
                column for column, name
                in tuned_name_mapping.items()
                if name == model_name
            ),
            None
        )
        if original_column not in original_lookup.index:
            raise ValueError(
                f"Original prediction column not found: {original_column}"
            )
        if tuned_column not in tuned_lookup.index:
            raise ValueError(
                f"Tuned prediction column not found: {tuned_column}"
            )
        original_errors = original_lookup.loc[
            original_column, "Total_Errors"
        ]
        tuned_errors = tuned_lookup.loc[
            tuned_column, "Total_Errors"
        ]
        comparison_rows.append({
            "Model": model_name,
            "Original_Errors": int(original_errors),
            "Tuned_Errors": int(tuned_errors),
            "Error_Change": int(tuned_errors - original_errors)
        })
    return pd.DataFrame(comparison_rows)