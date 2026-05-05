# src/forecasting_model.py - ML Engineer + MLOps roles
import os
import mlflow
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
from src import config

def train_forecast_model(train_df, test_df):
    """Train demand forecasting model with MLflow tracking"""
    print(" Training Forecasting Model...")
    
    # Feature preparation
    feat_cols = ["lag_1", "lag_7", "rolling_mean_7"]
    assembler = VectorAssembler(inputCols=feat_cols, outputCol="features")
    
    # Model setup
    rf = RandomForestRegressor(featuresCol="features", labelCol="sales", seed=42)
    pipeline = Pipeline(stages=[assembler, rf])
    
    # Hyperparameter tuning grid
    paramGrid = ParamGridBuilder() \
        .addGrid(rf.numTrees, [50, 100]) \
        .addGrid(rf.maxDepth, [5, 10]) \
        .build()
    
    evaluator = RegressionEvaluator(labelCol="sales", predictionCol="prediction", metricName="rmse")
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        trainRatio=0.8
    )
    
    # Train with MLflow tracking
    with mlflow.start_run(run_name="forecast_rf"):
        model = tvs.fit(train_df)
        best_pipeline = model.bestModel
        
        # Evaluate
        preds = best_pipeline.transform(test_df)
        rmse = evaluator.evaluate(preds)
        mae = RegressionEvaluator(labelCol="sales", predictionCol="prediction", metricName="mae").evaluate(preds)
        r2_val = preds.selectExpr("corr(sales, prediction)").collect()[0][0]
        r2_val = float(r2_val) if r2_val is not None else 0.0
        
        # Log metrics & params to MLflow
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("tuning_method", "TrainValidationSplit")
        mlflow.log_param("feature_columns", feat_cols)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("R2", r2_val)
        
        # Save model locally (Windows-safe, no winutils needed)
        os.makedirs(config.MODEL_EXPORT_DIR, exist_ok=True)
        local_path = os.path.join(config.MODEL_EXPORT_DIR, "forecast_model_native")
        
        try:
            best_pipeline.write().overwrite().save(local_path)
            mlflow.log_param("model_artifact_path", local_path)
            print(f"💾 Model saved & tracked: {local_path}")
        except Exception as e:
            print(f"⚠️ Local save failed: {e}")
            mlflow.log_param("model_saved", "False")
        
        print(f"✅ Forecast RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2_val:.4f}")
    
    return best_pipeline