
# 🛒 E-commerce Demand Forecasting & Customer Segmentation

> End-to-end production-ready pipeline for e-commerce demand forecasting and customer segmentation using Apache Spark and MLflow. Built to simulate a full data team workflow: **Data Engineering → EDA → ML Engineering → Big Data Optimization → MLOps Deployment**.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PySpark](https://img.shields.io/badge/PySpark-3.4+-orange.svg)](https://spark.apache.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10+-red.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🚀 Features
- 🔹 **Automated Data Ingestion & Cleaning**: Drop duplicates, handle nulls, parse timestamps, and optimize with `repartition()` + `cache()`
- 🔹 **Time-Series Feature Engineering**: `lag_1`, `lag_7`, `rolling_mean_7` using distributed Spark Window functions
- 🔹 **Customer Segmentation**: RFM + Behavioral features, scaled & clustered with `KMeans`, optimized via Silhouette Score
- 🔹 **Hyperparameter Tuning**: `TrainValidationSplit` with `RandomForestRegressor` (numTrees, maxDepth)
- 🔹 **MLflow Tracking**: Full experiment logging for metrics, parameters, and model paths
- 🔹 **Big Data Optimizations**: AQE enabled, controlled shuffle partitions, in-memory caching, Parquet-ready output
- 🔹 **Windows-Compatible**: No `winutils.exe` or `HADOOP_HOME` dependency. Uses Spark native save/load
- 🔹 **Deployment-Ready**: `deploy_model.py` loads tracked models via MLflow Run ID for quick inference

---

## 🛠️ Tech Stack
| Component | Technology |
|-----------|------------|
| Language | Python 3.11+ |
| Big Data | Apache Spark 3.4+ (PySpark) |
| MLOps | MLflow 2.10+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Deployment | CLI Inference, FastAPI-ready architecture |

---

## 📁 Project Structure
