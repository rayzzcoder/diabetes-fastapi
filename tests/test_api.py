from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Welcome to the Diabetes Prediction API"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_model_info():
    response = client.get("/model")

    assert response.status_code == 200
    assert response.json()["model_name"] == "RandomForestClassifier"


def test_valid_prediction():
    payload = {
        "age": 45,
        "sex": 1,
        "bmi": 28.5,
        "systolic_bp": 130,
        "diastolic_bp": 85,
        "fasting_glucose": 110,
        "hba1c": 5.8,
        "fasting_insulin": 12,
        "total_cholesterol": 190,
        "hdl": 50,
        "ldl": 110,
        "triglycerides": 140,
        "smoker": 0,
        "physically_active": 1,
        "family_history_diabetes": 0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "RandomForestClassifier"
    assert data["prediction"] in [0, 1]
    assert data["result"] in ["Diabetic", "Non-Diabetic"]


def test_missing_field():
    payload = {
        "sex": 1,
        "bmi": 28.5
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_age():
    payload = {
        "age": -5,
        "sex": 1,
        "bmi": 28.5,
        "systolic_bp": 130,
        "diastolic_bp": 85,
        "fasting_glucose": 110,
        "hba1c": 5.8,
        "fasting_insulin": 12,
        "total_cholesterol": 190,
        "hdl": 50,
        "ldl": 110,
        "triglycerides": 140,
        "smoker": 0,
        "physically_active": 1,
        "family_history_diabetes": 0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
