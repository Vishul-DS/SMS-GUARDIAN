"""Copy the chart images used by the README into 14_GitHub_Documentation/assets/.

Run from anywhere:
    python 14_GitHub_Documentation/collect_assets.py

What it does, in plain words:
  1. Finds the main project folder (one level above this file).
  2. For each chart listed below, looks for the original image in its notebook folder.
  3. Copies it into assets/ under a short, stable name, or reports that it is missing.
"""

from pathlib import Path
import shutil

# Folder that contains this script, and the main project folder above it.
DOC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DOC_DIR.parent
ASSETS_DIR = DOC_DIR / "assets"

# "where the notebook saved it" -> "name used in the README"
IMAGES = {
    "10_Model_Evaluation/outputs/visualizations/f1_score_comparison.png": "f1_comparison.png",
    "10_Model_Evaluation/outputs/visualizations/combined_metrics_comparison.png": "metrics_comparison.png",
    "10_Model_Evaluation/outputs/visualizations/roc_auc_comparison.png": "roc_auc_comparison.png",
    "10_Model_Evaluation/outputs/confusion_matrices/tf_idf_svm_confusion_matrix.png": "best_model_confusion_matrix.png",
    "12_Error_Analysis/outputs/visualizations/original_vs_tuned_errors.png": "errors_before_after_tuning.png",
    "12_Error_Analysis/outputs/visualizations/false_positive_vs_false_negative.png": "false_positive_vs_false_negative.png",
}


def main():
    ASSETS_DIR.mkdir(exist_ok=True)  # create assets/ if it does not exist yet

    copied, missing = [], []
    for source_text, new_name in IMAGES.items():
        source = PROJECT_DIR / source_text
        if source.exists():
            shutil.copy2(source, ASSETS_DIR / new_name)  # copy2 keeps the file date
            copied.append(new_name)
        else:
            missing.append(source_text)

    print(f"Copied {len(copied)} image(s) to {ASSETS_DIR}")
    for name in copied:
        print("  OK     ", name)
    for text in missing:
        print("  MISSING", text)

    if not (ASSETS_DIR / "app_screenshot.png").exists():
        print("\nNote: assets/app_screenshot.png does not exist yet.")
        print("Take a screenshot of the running app and save it with that name.")


if __name__ == "__main__":
    main()
