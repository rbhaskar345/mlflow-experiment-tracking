import mlflow
import mlflow.pyfunc
import numpy as np

# Set tracking URI (same as train.py!)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

print("Loading best model from MLflow Registry...")

# Load latest model from registry
model = mlflow.pyfunc.load_model(
    "models:/OutletClassifier/latest"
)

print("Model loaded successfully!")

# Sample outlet data (10 features)
sample_outlets = np.array([
    [1.2, 0.5, -0.3, 2.1, 0.8,
    -1.2, 0.4, 1.1, -0.7, 0.9],
    
    [-0.5, -1.2, 0.8, -0.3, 1.1,
     0.4, -0.7, 0.9, 2.1, -1.2],
    
    [2.1, 1.5, 0.3, -0.8, 1.2,
     0.8, 1.1, -0.4, 0.6, 1.3]
])

# Predict
predictions = model.predict(sample_outlets)

tiers = {0: "Low Performer", 1: "High Performer"}

print("\nPredictions:")
print("-" * 40)
for i, pred in enumerate(predictions):
    print(f"Outlet {i+1}: {tiers[int(pred)]}")

print("\nDone!")