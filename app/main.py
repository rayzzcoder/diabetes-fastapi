from fastapi import FastAPI
from app.schemas import DiabetesInput, PredictionResponse
from app.model import predict_diabetes, model

app = FastAPI(
    title="Diabetes Prediction API",
    description="A machine learning API that predicts diabetes using a trained Random Forest classifier.",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to the Diabetes Prediction API",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }

@app.get("/model")
def model_info():
    return {
        "model_name": type(model).__name__,
        "model_type": "Random Forest Classifier",
        "features": 15
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(data: DiabetesInput):

    prediction = predict_diabetes(data.model_dump())

    result = "Diabetic" if prediction == 1 else "Non-Diabetic"

    return PredictionResponse(
        model_name=type(model).__name__,
        prediction=prediction,
        result=result
    )