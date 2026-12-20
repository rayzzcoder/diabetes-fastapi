from pydantic import BaseModel, Field


class DiabetesInput(BaseModel):
    age: float = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1)
    bmi: float = Field(..., gt=0, le=100)
    systolic_bp: float = Field(..., gt=0, le=300)
    diastolic_bp: float = Field(..., gt=0, le=200)
    fasting_glucose: float = Field(..., gt=0, le=600)
    hba1c: float = Field(..., ge=0, le=20)
    fasting_insulin: float = Field(..., ge=0)
    total_cholesterol: float = Field(..., gt=0)
    hdl: float = Field(..., gt=0)
    ldl: float = Field(..., ge=0)
    triglycerides: float = Field(..., ge=0)
    smoker: int = Field(..., ge=0, le=1)
    physically_active: int = Field(..., ge=0, le=1)
    family_history_diabetes: int = Field(..., ge=0, le=1)


class PredictionResponse(BaseModel):
    model_name: str
    prediction: int
    result: str
