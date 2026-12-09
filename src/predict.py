
import joblib
import pandas as pd

# Charger le modèle et le scaler
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Exemple d'un nouveau client
client = pd.DataFrame([{
    "CreditScore": 600,
    "Gender": 1,
    "Age": 40,
    "Tenure": 3,
    "Balance": 60000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 50000,
    "Geography_Germany": 0,
    "Geography_Spain": 0
}])

# Normaliser les données
client_scaled = scaler.transform(client)

# Faire la prédiction
prediction = model.predict(client_scaled)
probability = model.predict_proba(client_scaled)[0][1]

print("Prédiction :", prediction[0])
print("Probabilité de départ :", round(probability * 100, 2), "%")

if prediction[0] == 1:
    print("Le client risque de quitter la banque.")
else:
    print("Le client devrait rester à la banque.")
