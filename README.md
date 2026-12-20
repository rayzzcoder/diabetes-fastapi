# Diabetes Prediction API

A REST API for diabetes prediction built using **FastAPI**, **Scikit-learn**, and **DVC**. The API serves a previously trained Random Forest classifier and accepts patient feature values to generate predictions.

This project is part of an MLOps coursework assignment focused on deploying a machine learning model through an API.

## Project Overview

The API accepts 15 input features, applies the saved Min-Max scaler, and passes the scaled data to a trained Random Forest classifier.

It returns:
- The model name
- The predicted class (`0` or `1`)
- A human-readable prediction result

**Important:** Model training and preprocessing were completed in Assignment 1. This project focuses on model serving and deployment.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| FastAPI | REST API development |
| Uvicorn | ASGI server |
| Scikit-learn | Random Forest inference and Min-Max scaling |
| Pandas | Input data handling |
| NumPy | Numerical operations |
| Joblib | Loading serialized model artifacts |
| Pydantic | Input validation and response schemas |
| DVC | Model artifact version tracking |
| Pytest | API testing |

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
├── .dvc/
├── .dvcignore
├── .gitignore
├── artifacts.dvc
├── requirements.txt
└── README.md
```

## Model Artifacts and DVC

The trained Random Forest model and fitted Min-Max scaler are tracked using DVC.

Tracked artifacts:

- `artifacts/random_forest.pkl`
- `artifacts/minmax_scaler.pkl`

DVC maintains artifact metadata in `artifacts.dvc`, while the actual artifact contents are stored in the local DVC cache.

The model files are excluded from Git, so GitHub contains the DVC tracking metadata rather than the binary artifacts.

**Current storage configuration:** DVC uses its local cache. No shared DVC remote has been configured. Consequently, the artifacts cannot currently be restored through `dvc pull` on a fresh machine.

To check artifact tracking:

```bash
dvc status
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rayzzcoder/diabetes-fastapi
cd diabetes-fastapi
```

### 2. Create a virtual environment

For Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Restore the model artifacts

The model and scaler must be available in the local `artifacts/` directory before running the API.

In the original development environment, these files are tracked in the local DVC cache. A fresh clone cannot retrieve them from GitHub because no shared DVC remote is configured.

### 5. Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Health check |
| GET | `/model` | Model information |
| POST | `/predict` | Generate a diabetes prediction |

## Interactive API Documentation

FastAPI automatically generates interactive API documentation.

**Swagger UI:**

`http://127.0.0.1:8000/docs`

**ReDoc:**

`http://127.0.0.1:8000/redoc`

You can use Swagger UI to submit prediction requests and inspect the API responses.

## Prediction Input

The `/predict` endpoint expects the following 15 features:

| Feature | Description |
|---|---|
| age | Age |
| sex | Encoded sex value |
| bmi | Body Mass Index |
| systolic_bp | Systolic blood pressure |
| diastolic_bp | Diastolic blood pressure |
| fasting_glucose | Fasting glucose |
| hba1c | HbA1c |
| fasting_insulin | Fasting insulin |
| total_cholesterol | Total cholesterol |
| hdl | HDL cholesterol |
| ldl | LDL cholesterol |
| triglycerides | Triglycerides |
| smoker | Encoded smoking status |
| physically_active | Encoded physical activity status |
| family_history_diabetes | Encoded family history status |

Example request:

```json
{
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
```

Example response structure:

```json
{
    "model_name": "RandomForestClassifier",
    "prediction": 0,
    "result": "Non-Diabetic"
}
```

The prediction shown is illustrative; actual output depends on the input data.

## Testing

### 1. Automated Tests

The API includes automated tests using Pytest and FastAPI's TestClient.

Run the tests:

```bash
python -m pytest -v
```

The current test suite covers:

- Root endpoint
- Health check
- Model information
- Valid prediction request
- Missing required fields
- Invalid input values

**Latest verification:** 6 tests passed.

### 2. Terminal API Testing (Windows CMD)

Start the FastAPI server in one terminal:

```cmd
uvicorn app.main:app --reload
```

Open a second CMD window and execute the following requests.

#### Test 1: Root endpoint

```cmd
curl.exe -i http://127.0.0.1:8000/
```

Expected status: `200 OK`

#### Test 2: Health check

```cmd
curl.exe -i http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"healthy"}
```

Expected status: `200 OK`

#### Test 3: Model information

```cmd
curl.exe -i http://127.0.0.1:8000/model
```

Expected response:

```json
{
  "model_name": "RandomForestClassifier",
  "model_type": "Random Forest Classifier",
  "features": 15
}
```

Expected status: `200 OK`

#### Test 4: Valid prediction request

```cmd
curl.exe -i -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"age\":45,\"sex\":1,\"bmi\":28.5,\"systolic_bp\":130,\"diastolic_bp\":85,\"fasting_glucose\":110,\"hba1c\":5.8,\"fasting_insulin\":12,\"total_cholesterol\":190,\"hdl\":50,\"ldl\":110,\"triglycerides\":140,\"smoker\":0,\"physically_active\":1,\"family_history_diabetes\":0}"
```

Expected response structure:

```json
{
  "model_name": "RandomForestClassifier",
  "prediction": 0,
  "result": "Non-Diabetic"
}
```

Expected status: `200 OK`

#### Test 5: Invalid input value

This request uses an invalid age of `-5`.

```cmd
curl.exe -i -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"age\":-5,\"sex\":1,\"bmi\":28.5,\"systolic_bp\":130,\"diastolic_bp\":85,\"fasting_glucose\":110,\"hba1c\":5.8,\"fasting_insulin\":12,\"total_cholesterol\":190,\"hdl\":50,\"ldl\":110,\"triglycerides\":140,\"smoker\":0,\"physically_active\":1,\"family_history_diabetes\":0}"
```

Expected status: `422 Unprocessable Entity`

#### Test 6: Missing required field

This request omits `family_history_diabetes`.

```cmd
curl.exe -i -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"age\":45,\"sex\":1,\"bmi\":28.5,\"systolic_bp\":130,\"diastolic_bp\":85,\"fasting_glucose\":110,\"hba1c\":5.8,\"fasting_insulin\":12,\"total_cholesterol\":190,\"hdl\":50,\"ldl\":110,\"triglycerides\":140,\"smoker\":0,\"physically_active\":1}"
```

Expected status: `422 Unprocessable Entity`

### Terminal Testing Results

All six terminal API tests were successfully executed and verified.

| Test | Expected HTTP Status | Result |
|---|---:|---|
| Root endpoint | 200 | Passed |
| Health check | 200 | Passed |
| Model information | 200 | Passed |
| Valid prediction | 200 | Passed |
| Invalid age | 422 | Passed |
| Missing required field | 422 | Passed |

## Important Disclaimer

This project uses a synthetic educational dataset. Its predictions are intended only for demonstrating machine learning deployment and API development.

It is not a clinically validated diagnostic system and must not be used for medical decisions.