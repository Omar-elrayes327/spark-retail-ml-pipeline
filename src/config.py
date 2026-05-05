# src/config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Data paths
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw", "global_ecommerce_forecasting.csv")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_MODELS = os.path.join(PROJECT_ROOT, "data", "models")

# Export paths for trained models
MODEL_EXPORT_DIR = os.path.join(PROJECT_ROOT, "models", "exported")

# Visualization paths
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

# Spark config
SPARK_APP_NAME = "EcomDemandForecasting"
REF_DATE = "2026-05-03"  # For Recency calculation in segmentation