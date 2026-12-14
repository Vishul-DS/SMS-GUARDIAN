import joblib
from pathlib import Path


# Locate the saved model
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent

MODEL_PATH = (
    PROJECT_DIR / "model" / "spam_guardian_pipeline.pkl"
)


# Load the trained pipeline
model = joblib.load(MODEL_PATH)


def predict_sms(message):
    """
    Predict whether an SMS message is Spam or Ham.

    Parameters:
        message (str): SMS message text.

    Returns:
        str: Spam or Ham.
    """

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    prediction = model.predict([message])[0]

    return "Spam" if prediction == 1 else "Ham"