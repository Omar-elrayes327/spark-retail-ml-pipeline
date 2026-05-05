# src/segmentation_model.py - ML Engineer + MLOps roles
import mlflow
import os
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F
from src import config

def train_segmentation_model(cust_df):
    """Train customer segmentation model with MLflow tracking"""
    print("🎯 Training Customer Segmentation Model...")
    feat_cols = ["recency", "frequency", "monetary", "avg_order_hour", "weekend_ratio"]
    
    # Feature pipeline
    assembler = VectorAssembler(inputCols=feat_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
    
    # Apply transformations
    assembled_df = assembler.transform(cust_df)
    scaler_model = scaler.fit(assembled_df)
    scaled_df = scaler_model.transform(assembled_df)
    
    best_sil, best_k, best_model = -1.0, 2, None
    
    with mlflow.start_run(run_name="customer_kmeans"):
        # Find optimal K using Silhouette Score
        for k in range(2, 8):
            kmeans = KMeans(featuresCol="features", k=k, seed=42, maxIter=50)
            model = kmeans.fit(scaled_df)
            preds = model.transform(scaled_df)
            
            sil = ClusteringEvaluator(featuresCol="features", metricName="silhouette").evaluate(preds)
            wssse = model.summary.trainingCost
            
            mlflow.log_metric(f"silhouette_k{k}", sil)
            mlflow.log_metric(f"wssse_k{k}", wssse)
            print(f"K={k} | Silhouette={sil:.4f} | WSSSE={wssse:.2f}")
            
            if sil > best_sil:
                best_sil, best_k, best_model = sil, k, model
        
        # Log best results
        mlflow.log_param("best_k", best_k)
        mlflow.log_metric("best_silhouette", best_sil)
        mlflow.log_param("feature_columns", feat_cols)
        
        # Save model locally (Windows-safe)
        os.makedirs(config.MODEL_EXPORT_DIR, exist_ok=True)
        local_path = os.path.join(config.MODEL_EXPORT_DIR, "segmentation_model_native")
        
        try:
            best_model.write().overwrite().save(local_path)
            mlflow.log_param("model_artifact_path", local_path)
            print(f"Segmentation model saved & tracked: {local_path}")
        except Exception as e:
            print(f"Local save failed: {e}")
            mlflow.log_param("model_saved", "False")
        
        # Show cluster profiles
        profiles = best_model.transform(scaled_df).groupBy("prediction").agg(
            *[F.avg(c).alias(f"avg_{c}") for c in feat_cols] + [F.count("customer_id").alias("count")]
        )
        profiles.show()
        print(f" Best K={best_k} | Silhouette={best_sil:.4f}")
    
    return best_model, assembler, scaler_model