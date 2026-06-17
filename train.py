import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────
# SETUP
# ─────────────────────────────────────

# Set MLflow experiment name
# All runs grouped under this experiment!
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Outlet_Performance_Classification")

# ─────────────────────────────────────
# CREATE DATASET
# ─────────────────────────────────────

print("Creating dataset...")

# Simulate FMCG outlet data
np.random.seed(42)
n_samples = 5000

# Features representing outlet KPIs
feature_names = [
    'monthly_sales',
    'visit_frequency',
    'order_value',
    'active_skus',
    'scheme_adoption',
    'payment_timeliness',
    'outlet_age_months',
    'competitor_presence',
    'population_density',
    'salesman_rating'
]

X, y = make_classification(
    n_samples=n_samples,
    n_features=10,
    n_informative=7,
    n_redundant=2,
    random_state=42
)

# Create DataFrame
df = pd.DataFrame(X, columns=feature_names)
df['performance_tier'] = y

print(f"Dataset: {df.shape}")
print(f"Class distribution:\n{df['performance_tier'].value_counts()}")

# Split data
X = df[feature_names]
y = df['performance_tier']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train size: {X_train.shape}")
print(f"Test size: {X_test.shape}")

# ─────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name):
    """Create and save confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Low Performer', 'High Performer'],
        yticklabels=['Low Performer', 'High Performer']
    )
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Save to file
    filename = f'confusion_matrix_{model_name}.png'
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    return filename

def log_metrics(y_true, y_pred, prefix=""):
    """Calculate and return all metrics"""
    return {
        f"{prefix}accuracy": round(
            accuracy_score(y_true, y_pred), 4),
        f"{prefix}f1_score": round(
            f1_score(y_true, y_pred), 4),
        f"{prefix}precision": round(
            precision_score(y_true, y_pred), 4),
        f"{prefix}recall": round(
            recall_score(y_true, y_pred), 4)
    }

# ─────────────────────────────────────
# MODEL 1: XGBOOST
# ─────────────────────────────────────

print("\n" + "="*50)
print("Training Model 1: XGBoost")
print("="*50)

# Parameters to track
xgb_params = {
    "model_type": "XGBoost",
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42
}

# Start MLflow run
with mlflow.start_run(run_name="XGBoost_v1"):
    
    # Log parameters
    mlflow.log_params(xgb_params)
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size", len(X_test))
    mlflow.log_param("features", len(feature_names))
    
    # Train model
    xgb_model = xgb.XGBClassifier(
        n_estimators=xgb_params["n_estimators"],
        max_depth=xgb_params["max_depth"],
        learning_rate=xgb_params["learning_rate"],
        subsample=xgb_params["subsample"],
        colsample_bytree=xgb_params["colsample_bytree"],
        random_state=xgb_params["random_state"],
        eval_metric='logloss',
        verbosity=0
    )
    xgb_model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred_train = xgb_model.predict(X_train_scaled)
    y_pred_test = xgb_model.predict(X_test_scaled)
    
    # Calculate metrics
    train_metrics = log_metrics(
        y_train, y_pred_train, "train_")
    test_metrics = log_metrics(
        y_test, y_pred_test, "test_")
    
    # Log metrics to MLflow
    mlflow.log_metrics(train_metrics)
    mlflow.log_metrics(test_metrics)
    
    # Log confusion matrix
    cm_file = plot_confusion_matrix(
        y_test, y_pred_test, "XGBoost")
    mlflow.log_artifact(cm_file)
    
    # Log model
    mlflow.xgboost.log_model(
        xgb_model, "model",
        registered_model_name="OutletClassifier"
    )
    
    # Print results
    print(f"Train Accuracy: {train_metrics['train_accuracy']}")
    print(f"Test Accuracy:  {test_metrics['test_accuracy']}")
    print(f"Test F1 Score:  {test_metrics['test_f1_score']}")
    
    xgb_accuracy = test_metrics['test_accuracy']

# ─────────────────────────────────────
# MODEL 2: RANDOM FOREST
# ─────────────────────────────────────

print("\n" + "="*50)
print("Training Model 2: Random Forest")
print("="*50)

rf_params = {
    "model_type": "RandomForest",
    "n_estimators": 200,
    "max_depth": 8,
    "max_features": "sqrt",
    "min_samples_split": 5,
    "random_state": 42
}

with mlflow.start_run(run_name="RandomForest_v1"):
    
    # Log parameters
    mlflow.log_params(rf_params)
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size", len(X_test))
    
    # Train model
    rf_model = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        max_features=rf_params["max_features"],
        min_samples_split=rf_params["min_samples_split"],
        random_state=rf_params["random_state"],
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred_train = rf_model.predict(X_train_scaled)
    y_pred_test = rf_model.predict(X_test_scaled)
    
    # Metrics
    train_metrics = log_metrics(
        y_train, y_pred_train, "train_")
    test_metrics = log_metrics(
        y_test, y_pred_test, "test_")
    
    # Log to MLflow
    mlflow.log_metrics(train_metrics)
    mlflow.log_metrics(test_metrics)
    
    # Feature importance plot
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance_df,
        x='importance',
        y='feature',
        palette='viridis'
    )
    plt.title('Feature Importance - Random Forest')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    
    # Log artifacts
    cm_file = plot_confusion_matrix(
        y_test, y_pred_test, "RandomForest")
    mlflow.log_artifact(cm_file)
    mlflow.log_artifact('feature_importance.png')
    
    # Log model
    mlflow.sklearn.log_model(
        rf_model, "model",
        registered_model_name="OutletClassifier"
    )
    
    print(f"Train Accuracy: {train_metrics['train_accuracy']}")
    print(f"Test Accuracy:  {test_metrics['test_accuracy']}")
    print(f"Test F1 Score:  {test_metrics['test_f1_score']}")
    
    rf_accuracy = test_metrics['test_accuracy']

# ─────────────────────────────────────
# MODEL 3: LIGHTGBM
# ─────────────────────────────────────

print("\n" + "="*50)
print("Training Model 3: LightGBM")
print("="*50)

lgb_params = {
    "model_type": "LightGBM",
    "n_estimators": 300,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_samples": 20,
    "random_state": 42
}

with mlflow.start_run(run_name="LightGBM_v1"):
    
    # Log parameters
    mlflow.log_params(lgb_params)
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size", len(X_test))
    
    # Train model
    lgb_model = lgb.LGBMClassifier(
        n_estimators=lgb_params["n_estimators"],
        num_leaves=lgb_params["num_leaves"],
        learning_rate=lgb_params["learning_rate"],
        max_depth=lgb_params["max_depth"],
        min_child_samples=lgb_params["min_child_samples"],
        random_state=lgb_params["random_state"],
        verbose=-1
    )
    lgb_model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred_train = lgb_model.predict(X_train_scaled)
    y_pred_test = lgb_model.predict(X_test_scaled)
    
    # Metrics
    train_metrics = log_metrics(
        y_train, y_pred_train, "train_")
    test_metrics = log_metrics(
        y_test, y_pred_test, "test_")
    
    # Log to MLflow
    mlflow.log_metrics(train_metrics)
    mlflow.log_metrics(test_metrics)
    
    # Log artifacts
    cm_file = plot_confusion_matrix(
        y_test, y_pred_test, "LightGBM")
    mlflow.log_artifact(cm_file)
    
    # Log model
    mlflow.sklearn.log_model(
        lgb_model, "model",
        registered_model_name="OutletClassifier"
    )
    
    print(f"Train Accuracy: {train_metrics['train_accuracy']}")
    print(f"Test Accuracy:  {test_metrics['test_accuracy']}")
    print(f"Test F1 Score:  {test_metrics['test_f1_score']}")
    
    lgb_accuracy = test_metrics['test_accuracy']

# ─────────────────────────────────────
# COMPARISON SUMMARY
# ─────────────────────────────────────

print("\n" + "="*50)
print("MODEL COMPARISON SUMMARY")
print("="*50)

models = {
    "XGBoost": xgb_accuracy,
    "Random Forest": rf_accuracy,
    "LightGBM": lgb_accuracy
}

for model, acc in sorted(
    models.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{model:15} Accuracy: {acc:.4f}")

best_model = max(models, key=models.get)
print(f"\n✅ Best Model: {best_model}")
print(f"   Accuracy: {models[best_model]:.4f}")
print("\nOpen MLflow UI to compare visually:")
print("Run: mlflow ui")
print("Go to: http://localhost:5000")