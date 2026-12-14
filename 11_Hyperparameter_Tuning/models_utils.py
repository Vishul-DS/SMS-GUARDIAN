#  MODEL UTILITIES
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
# CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "tuned_models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)
# 1. GENERATE MODEL FILENAMES

def get_model_filename(model_name):
    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".pkl"
    )
    return filename
# 2. SAVE A MODEL

def save_model(model, model_name):
    filename = get_model_filename(model_name)
    file_path = MODEL_DIR / filename
    joblib.dump(
        model,
        file_path
    )
    print(f"Model saved successfully: {filename}")
    return file_path
# 3. LOAD A MODEL

def load_model(model_name):
    filename = get_model_filename(model_name)
    file_path = MODEL_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"Model not found: {file_path}"
        )
    model = joblib.load(file_path)
    print(f"Model loaded successfully: {filename}")
    return model
# 4. SAVE ALL MODELS

def save_all_models(best_models):
    saved_files = []
    for model_name, model in best_models.items():
        file_path = save_model(
            model,
            model_name
        )
        saved_files.append(file_path)
    print("\nTotal models saved:", len(saved_files))
    return saved_files
# 5. LOAD ALL MODELS

def load_all_models(model_names):
    loaded_models = {}
    for model_name in model_names:
        loaded_models[model_name] = load_model(
            model_name
        )
    print("\nTotal models loaded:", len(loaded_models))
    return loaded_models
# 6. GENERATE WORD2VEC AVERAGE EMBEDDINGS

def get_average_embedding(
    message,
    word2vec_model,
    vector_size=100
):
    words = str(message).split()
    word_vectors = []
    for word in words:
        if word in word2vec_model.wv:
            word_vectors.append(
                word2vec_model.wv[word]
            )
    if len(word_vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(
        word_vectors,
        axis=0
    )

# 7. CONVERT MESSAGES INTO EMBEDDINGS

def create_word2vec_features(
    messages,
    word2vec_model,
    vector_size=100
):
    embeddings = np.array([
        get_average_embedding(
            message,
            word2vec_model,
            vector_size
        )
        for message in messages
    ])
    return embeddings
# 8. EVALUATE MODEL PREDICTIONS

def evaluate_predictions(
    y_true,
    y_pred,
    model_name
):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()
    results = {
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
    }
    return results
# 9. CREATE MODEL COMPARISON DATAFRAME

def create_model_comparison(
    y_true,
    model_predictions
):
    results = []
    for model_name, predictions in model_predictions.items():
        model_results = evaluate_predictions(
            y_true,
            predictions,
            model_name
        )
        results.append(model_results)
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values(
        by="F1_Score",
        ascending=False
    ).reset_index(drop=True)
    return comparison_df
# 10. SAVE TUNING RESULTS

def save_tuning_results(
    tuning_results,
    output_name="tuning_results.csv"
):
    df = pd.DataFrame(tuning_results)
    file_path = OUTPUT_DIR / output_name
    df.to_csv(
        file_path,
        index=False
    )
    print("Tuning results saved:", file_path)
    return df

# 11. SAVE MODEL COMPARISON

def save_model_comparison(
    comparison_df,
    output_name="tuned_model_comparison.csv"
):
    file_path = OUTPUT_DIR / output_name
    comparison_df.to_csv(
        file_path,
        index=False
    )
    print("Model comparison saved:", file_path)
