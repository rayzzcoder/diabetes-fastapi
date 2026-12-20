# Diabetes Prediction API

A machine learning API built with **FastAPI** that serves a trained Random Forest classifier to predict diabetes from patient input data.

This project is Assignment 2 of the MLOps coursework and builds on Assignment 1, where the model was trained and evaluated using Scikit-learn.

## Project Overview

The API accepts 15 input features, applies the previously fitted Min-Max scaler, and returns a diabetes prediction.

### Model and Artifacts

- **Model:** Random Forest Classifier
- **Preprocessing:** Min-Max Scaling
- **Model serialization:** Joblib
- **Artifact tracking:** DVC (local cache)

The trained model and scaler are tracked using DVC:

- `artifacts/random_forest.pkl`
- `artifacts/minmax_scaler.pkl`

The model is loaded at application startup. Incoming data is transformed using the saved scaler before prediction.

## Tech Stack

- Python
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Pydantic
- DVC
- Pytest

## Project Structure

```text
diabetes-fastapi/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   └── schemas.py
│
├── artifacts/
│   ├── minmax_scaler.pkl
│   └── random_forest.pkl
│
├── tests/
│   └── test_api.py
│
├── artifacts.dvc
├── .dvc/
├── .dvcignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd diabetes-fastapi
```

### 2. Create and activate a virtual environment

Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install DVC

```bash
python -m pip install dvc
```

### 5. Restore model artifacts

```bash
dvc pull
```

For this project, artifacts are currently stored in a local DVC cache. To reproduce the environment on another machine, configure and populate a shared DVC remote first.

## Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | API health check |
| GET | `/model` | Model information |
| POST | `/predict` | Generate a diabetes prediction |

### Interactive API Documentation

FastAPI automatically generates Swagger UI:

`http://127.0.0.1:8000/docs`

Alternative documentation:

`http://127.0.0.1:8000/redoc`

## Run Tests

```bash
pytest -v
```

The test suite covers:

- Root endpoint
- Health endpoint
- Model information
- Valid prediction requests
- Missing input fields
- Invalid input values

## Important Note

This project uses a synthetic educational dataset. Predictions are intended for learning and demonstrating machine learning model deployment. They are not medical diagnoses and should not be used for clinical decisions.