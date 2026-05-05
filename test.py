# test_mlflow.py
import mlflow
import os

# Use folder backend for simplicity
mlflow.set_tracking_uri("./test_mlruns")
exp = mlflow.set_experiment("test_exp")

with mlflow.start_run():
    mlflow.log_metric("accuracy", 0.95)
    mlflow.log_param("model", "test")
    print("✅ Test run logged!")

print(f"Experiment ID: {exp.experiment_id}")
print("Now run: mlflow ui --backend-store-uri ./test_mlruns")