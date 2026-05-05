# src/feature_engineering.py - ML Engineer role
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from src import config

def prepare_forecast_data(df):
    """Prepare time-series features for demand forecasting"""
    print(" Preparing forecasting dataset...")
    
    # Daily aggregation
    daily = df.groupBy(F.to_date("order_datetime").alias("order_date")) \
              .agg(F.sum("sales_amount_gbp").alias("sales")) \
              .orderBy("order_date")
    
    # Time-series features using Window functions
    w = Window.orderBy("order_date")
    daily = daily.withColumn("lag_1", F.lag("sales", 1).over(w)) \
                 .withColumn("lag_7", F.lag("sales", 7).over(w)) \
                 .withColumn("rolling_mean_7", F.avg("sales").over(w.rowsBetween(-7, 0)))
    
    daily = daily.dropna()  # Remove rows with null lag values
    return daily.cache()

def prepare_segmentation_data(df):
    """Prepare RFM + behavioral features for customer segmentation"""
    print("\nPreparing segmentation dataset (RFM + Behavioral)...\n")
    ref = config.REF_DATE
    
    cust = df.groupBy("customer_id").agg(
        # Recency: days since last order
        F.datediff(F.lit(ref), F.to_date(F.max("order_datetime"))).alias("recency"),
        # Frequency: total orders
        F.count("order_datetime").alias("frequency"),
        # Monetary: total spent
        F.sum("sales_amount_gbp").alias("monetary"),
        # Behavioral: avg order hour
        F.avg("order_hour").alias("avg_order_hour"),
        # Behavioral: weekend shopping ratio
        (F.sum("is_weekend") / F.count("order_datetime")).alias("weekend_ratio")
    )
    
    # Handle nulls safely
    for c in ["recency", "frequency", "monetary", "avg_order_hour", "weekend_ratio"]:
        cust = cust.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(0.0)))
    
    return cust.cache()