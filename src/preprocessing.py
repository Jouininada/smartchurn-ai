
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger le dataset
df = pd.read_csv("data/Churn_Modelling (3).csv")

# Supprimer les colonnes inutiles
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Encoder les variables catégorielles
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

df = pd.get_dummies(df, columns=["Geography"], drop_first=True, dtype=int)

# Séparer les variables explicatives et la cible
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Diviser les données : 80 % entraînement, 20 % test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normaliser les variables numériques
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Préparation des données terminée !")
print("X_train :", X_train_scaled.shape)
print("X_test :", X_test_scaled.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)
