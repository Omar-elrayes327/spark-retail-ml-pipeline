# main.py - Entry point for full pipeline
import os
import shutil
from src import config
from src.data_ingestion import init_spark, load_and_clean
from src.eda_visualization import run_eda
from src.feature_engineering import prepare_forecast_data, prepare_segmentation_data
from src.forecasting_model import train_forecast_model
from src.segmentation_model import train_segmentation_model
import mlflow

def main():
    print("🚀 Starting E-commerce Demand & Segmentation Pipeline...")
    
    # Optional: Clean old runs for fresh start (remove if keeping history)
    mlruns_folder = os.path.join(os.getcwd(), "mlruns")
    if os.path.exists(mlruns_folder):
        shutil.rmtree(mlruns_folder)
        print("🗑️ Cleaned old MLflow data")
    
    # ✅ MLflow Setup - FOLDER BACKEND (Most reliable on Windows)
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    mlflow.set_tracking_uri("./mlruns")  # ← Folder, NOT sqlite
    exp = mlflow.set_experiment("ecom_demand_forecasting")
    print(f"✅ MLflow Ready | Experiment: '{exp.name}' | ID: {exp.experiment_id}")
    print(f"📁 Tracking URI: {mlflow.get_tracking_uri()}")
    
    # Initialize Spark & Load Data
    spark = init_spark()
    df = load_and_clean(spark)
    
    # Run EDA (Data Analyst role)
    run_eda(df)
    
    # 🔮 Forecasting Pipeline (ML Engineer role)
    print("\n🔮 Training Forecasting Model...")
    forecast_df = prepare_forecast_data(df)
    count = forecast_df.count()
    train_f = forecast_df.limit(int(count * 0.8))
    test_f = forecast_df.subtract(train_f)
    best_forecast = train_forecast_model(train_f, test_f)
    
    # 🎯 Segmentation Pipeline (ML Engineer role)
    print("\n🎯 Training Segmentation Model...")
    cust_df = prepare_segmentation_data(df)
    best_seg, _, _ = train_segmentation_model(cust_df)
    
    # Cleanup
    spark.stop()
    
    print("\n" + "="*60)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📊 View results: mlflow ui --backend-store-uri ./mlruns --port 5000")
    print(f"🌐 Open browser: http://127.0.0.1:5000")
    print(f"📦 Models saved to: {config.MODEL_EXPORT_DIR}")
    print(f"📈 Plots saved to: {config.PLOTS_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()