from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="SmartChurn AI",
    description="Prediction du desabonnement des clients d'une banque",
    version="1.0.0",
)


class Customer(BaseModel):
    CreditScore: int = Field(..., examples=[600])
    Geography: str = Field(..., examples=["France"])
    Gender: str = Field(..., examples=["Female"])
    Age: int = Field(..., examples=[42])
    Tenure: int = Field(..., examples=[3])
    Balance: float = Field(..., examples=[60000.0])
    NumOfProducts: int = Field(..., examples=[1])
    HasCrCard: int = Field(..., examples=[1])
    IsActiveMember: int = Field(..., examples=[0])
    EstimatedSalary: float = Field(..., examples=[50000.0])


@app.get("/")
def home():
    return {"message": "SmartChurn AI est en ligne", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])
    num_cols = [c for c in data.columns if c not in ["Geography", "Gender"]]
    data[num_cols] = data[num_cols].astype("float64")

    proba = float(model.predict_proba(data)[0][1])
    prediction = int(proba >= 0.5)

    return {
        "churn_prediction": prediction,
        "churn_probability": round(proba, 4),
        "message": "Le client risque de partir" if prediction == 1 else "Le client devrait rester",
    }
