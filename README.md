# SmartChurn AI

Plateforme MLOps de prediction du desabonnement des clients d'une banque
(dataset Churn_Modelling : 10 000 clients, cible `Exited`).

## Architecture

```mermaid
flowchart LR
    A[Dataset CSV<br/>versionne avec DVC] --> B[Entrainement<br/>src/train.py]
    B --> C[MLflow<br/>runs, metriques, registre]
    B --> D[models/best_model.joblib]
    D --> E[API FastAPI<br/>src/api.py]
    E --> F[Conteneur Docker<br/>port 8001]
    G[Tests pytest] --> E
```

## Outils utilises

| Etape | Outil |
|---|---|
| Donnees et pretraitement | Pandas, Scikit-learn (Pipeline) |
| Versionnement des donnees | DVC |
| Suivi des experiences et registre des modeles | MLflow |
| API de prediction | FastAPI + Uvicorn |
| Conteneurisation | Docker |
| Tests | Pytest |
| Versionnement du code | Git |

## Resultats

Un premier essai sans correction avait un recall de 0.19 (le modele ratait 81 % des clients
partants). Le desequilibre des classes a ete corrige avec `class_weight="balanced"`.

| Modele | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.714 | 0.387 | 0.700 | 0.499 | 0.777 |
| Random Forest (retenu) | 0.819 | 0.542 | 0.710 | 0.615 | 0.858 |

Le meilleur modele (F1) est enregistre automatiquement dans `models/best_model.joblib`.

## Lancer le projet

Serveur MLflow :

    mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

Entrainement :

    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python src/train.py

Tests :

    python -m pytest -v

API avec Docker :

    docker build -t smartchurn-api .
    docker run -d --name smartchurn -p 8001:8000 smartchurn-api

Documentation interactive : http://127.0.0.1:8001/docs

## Exemple de prediction

    curl -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" \
      -d '{"CreditScore":520,"Geography":"Germany","Gender":"Female","Age":55,"Tenure":2,"Balance":120000,"NumOfProducts":1,"HasCrCard":1,"IsActiveMember":0,"EstimatedSalary":60000}'

Reponse :

    {"churn_prediction":1,"churn_probability":0.9444,"message":"Le client risque de partir"}

## Structure

    data/        dataset (suivi par DVC)
    notebooks/   notebook de depart
    src/         train.py (entrainement + MLflow), api.py (FastAPI)
    tests/       tests pytest de l'API
    Dockerfile   image de l'API
