from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)

RISKY = {
    "CreditScore": 520, "Geography": "Germany", "Gender": "Female",
    "Age": 55, "Tenure": 2, "Balance": 120000, "NumOfProducts": 1,
    "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 60000,
}
LOYAL = {
    "CreditScore": 750, "Geography": "France", "Gender": "Male",
    "Age": 30, "Tenure": 8, "Balance": 0, "NumOfProducts": 2,
    "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 80000,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_valid_format():
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert body["churn_prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_risky_client_has_higher_probability_than_loyal_client():
    risky = client.post("/predict", json=RISKY).json()["churn_probability"]
    loyal = client.post("/predict", json=LOYAL).json()["churn_probability"]
    assert risky > loyal


def test_invalid_input_is_rejected():
    r = client.post("/predict", json={"CreditScore": "abc"})
    assert r.status_code == 422
