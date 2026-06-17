# MLflow Experiment Tracking

ML experiment tracking with MLflow comparing
XGBoost, Random Forest and LightGBM models
for outlet performance classification.

## Features
- Track parameters and metrics for each model
- Compare models visually in MLflow dashboard
- Register best model in Model Registry
- Load and predict from registered model

## Models Compared
- XGBoost
- Random Forest
- LightGBM

## Run Training
python train.py

## View Dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db
Open: http://localhost:5000

## Run Predictions
python predict.py

## Author
Bhaskar R - Senior ML Engineer