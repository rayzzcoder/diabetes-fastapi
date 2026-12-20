import joblib
import pandas as pd
from pathlib import Path


# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained artifacts
MODEL_PATH = BASE_DIR / "artifacts" / "random_forest.pkl"
SCALER_PATH = BASE_DIR / "artifacts" / "minmax_scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# Feature order must match Assignment 1
FEATURES = [
    "age",
    "sex",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "fasting_insulin",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",
    "smoker",
    "physically_active",
    "family_history_diabetes",
]


def predict_diabetes(patient_data: dict) -> int:
    """
    Generate a diabetes prediction from raw patient data.
    """

    # Convert input dictionary into a DataFrame
    input_df = pd.DataFrame([patient_data], columns=FEATURES)

    # Scale using the scaler fitted during Assignment 1
    scaled_input = scaler.transform(input_df)

    # Preserve feature names for the trained model
    scaled_df = pd.DataFrame(scaled_input, columns=FEATURES)

    # Generate prediction
    prediction = model.predict(scaled_df)

    return int(prediction[0])