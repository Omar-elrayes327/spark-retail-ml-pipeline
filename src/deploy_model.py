# src/deploy_model.py - MLOps Engineer role
import mlflow
import argparse
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
import pandas as pd

def load_model(run_id: str, model_type: str = "forecast"):
    """Load model using path logged in MLflow"""
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    
    model_path = run.data.params.get("model_artifact_path")
    if not model_path:
        raise ValueError(f"No model path found in run {run_id}")
    
    print(f"📦 Loading {model_type} model from: {model_path}")
    return PipelineModel.load(model_path)

def predict_forecast(model, input_data: pd.DataFrame) -> pd.DataFrame:
    """Generate demand predictions"""
    spark = SparkSession.builder.appName("DeployForecast").getOrCreate()
    sdf = spark.createDataFrame(input_data)
    return model.transform(sdf).select("prediction").toPandas()

def predict_segmentation(model, input_data: pd.DataFrame) -> pd.DataFrame:
    """Assign customers to segments"""
    spark = SparkSession.builder.appName("DeploySegmentation").getOrCreate()
    sdf = spark.createDataFrame(input_data)
    return model.transform(sdf).select("prediction").toPandas()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True, help="MLflow Run ID")
    parser.add_argument("--type", choices=["forecast", "segmentation"], default="forecast")
    parser.add_argument("--test", action="store_true", help="Run quick test")
    args = parser.parse_args()
    
    model = load_model(args.run_id, args.type)
    print("✅ Model loaded successfully!")
    
    if args.test:
        if args.type == "forecast":
            test_data = pd.DataFrame({
                "lag_1": [1000.0, 1200.0],
                "lag_7": [950.0, 1100.0],
                "rolling_mean_7": [980.0, 1150.0]
            })
            result = predict_forecast(model, test_data)
        else:
            test_data = pd.DataFrame({
                "recency": [10.0, 30.0],
                "frequency": [5.0, 2.0],
                "monetary": [500.0, 150.0],
                "avg_order_hour": [14.0, 9.0],
                "weekend_ratio": [0.2, 0.8]
            })
            result = predict_segmentation(model, test_data)
        
        print("🔮 Predictions:\n", result)
    else:
        print(f"🚀 {args.type} model ready. Use predict_*() for inference.")