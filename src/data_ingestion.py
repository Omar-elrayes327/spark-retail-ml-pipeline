# src/data_ingestion.py
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from src import config
import os

def init_spark():
    """Initialize Spark with optimization configs"""
    os.makedirs(config.DATA_PROCESSED, exist_ok=True)
    return SparkSession.builder \
        .appName(config.SPARK_APP_NAME) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.shuffle.partitions", "8") \
        .config("spark.driver.memory", "2g") \
        .config("spark.executor.memory", "2g") \
        .getOrCreate()

def load_and_clean(spark):
    """Load, clean, and optimize data - Big Data Engineer role"""
    print("📥 Loading & cleaning data...")
    
    df = spark.read.csv(config.DATA_RAW, header=True, inferSchema=True)
    print(f"📊 Original: {df.count()} rows, {len(df.columns)} cols")
    
    # Data cleaning
    df = df.dropna().dropDuplicates()
    df = df.withColumn("order_datetime", F.to_timestamp(F.col("order_datetime")))
    
    # 🚀 Big Data Optimization (PDF Requirement)
    df = df.repartition(8)  # Redistribute for parallel processing
    df = df.cache()         # Cache in memory for faster access
    df.count()              # Force materialization of cache
    
    print("✅ Data cleaned, repartitioned & cached")
    return df