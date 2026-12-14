import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

def evaluate_model(model_name, y_true, y_pred):
    results = {
        'Model': model_name,
        'Accuracy': accuracy_score(
            y_true,
            y_pred
        ),
        'Precision': precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        'Recall': recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        'F1_Score': f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    }
    return results

def create_results_dataframe(results):
    return pd.DataFrame(results)