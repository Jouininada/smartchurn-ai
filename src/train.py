
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Configuration ----------
ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = [
    ROOT / "data" / "Churn_Modelling.csv",
    ROOT / "Churn_Modelling.csv",
]
DATA_PATH = next((p for p in CANDIDATES if p.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError("Churn_Modelling.csv introuvable (data/ ou racine du projet)")

EXPERIMENT_NAME = "SmartChurn_AI"
TARGET = "Exited"
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]
CAT_COLS = ["Geography", "Gender"]

tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
if tracking_uri:
    mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment(EXPERIMENT_NAME)

# ---------- Donnees ----------
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=DROP_COLS)

X = df.drop(columns=[TARGET])
y = df[TARGET]

num_cols = [c for c in X.columns if c not in CAT_COLS]
X[num_cols] = X[num_cols].astype("float64")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def build_pipeline(model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}

registry_names = {
    "Logistic Regression": "SmartChurn_LogisticRegression",
    "Random Forest": "SmartChurn_RandomForest",
}

# ---------- Entrainement + MLflow ----------
best = {"name": None, "f1": -1.0, "pipeline": None}

for name, model in models.items():
    pipeline = build_pipeline(model)

    with mlflow.start_run(run_name=name):
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }

        mlflow.log_param("model_type", name)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=registry_names[name],
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )

        print(f"\nModele : {name}")
        for k, v in metrics.items():
            print(f"{k:>10} : {v:.3f}")

        if metrics["f1"] > best["f1"]:
            best = {"name": name, "f1": metrics["f1"], "pipeline": pipeline}

# ---------- Sauvegarde locale du meilleur modele ----------
models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)
joblib.dump(best["pipeline"], models_dir / "best_model.joblib")
print(f"\nMeilleur modele (F1) : {best['name']} -> models/best_model.joblib")

