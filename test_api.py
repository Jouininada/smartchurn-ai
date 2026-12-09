import json
import urllib.request

client = {
    "CreditScore": 520, "Geography": "Germany", "Gender": "Female",
    "Age": 55, "Tenure": 2, "Balance": 120000, "NumOfProducts": 1,
    "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 60000,
}

req = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(client).encode(),
    headers={"Content-Type": "application/json"},
)

try:
    with urllib.request.urlopen(req) as r:
        print("OK - l'API fonctionne !")
        print(json.loads(r.read()))
except Exception as e:
    print("ERREUR :", e)
