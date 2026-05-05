# src/eda_visualization.py - Data Analyst role
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Windows
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from src import config
from pyspark.sql import functions as F

def run_eda(spark_df):
    """Perform EDA and save visualizations"""
    print("📊 Running EDA & Visualization...")
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    
    # Daily sales aggregation
    daily = spark_df.groupBy(F.to_date("order_datetime").alias("date")) \
                    .agg(F.sum("sales_amount_gbp").alias("daily_sales")) \
                    .orderBy("date").toPandas()
    daily["date"] = pd.to_datetime(daily["date"])
    
    # 1. Sales Trend Plot
    plt.figure(figsize=(12, 6))
    plt.plot(daily["date"], daily["daily_sales"], linewidth=1.2, color="#2196F3")
    plt.title("Daily Sales Trend", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Sales (GBP)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, "sales_trend.png"), dpi=150)
    plt.close()
    
    # 2. Outlier Detection (IQR Method)
    Q1 = daily["daily_sales"].quantile(0.25)
    Q3 = daily["daily_sales"].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    outliers = daily[(daily["daily_sales"] < lower) | (daily["daily_sales"] > upper)]
    print(f"🚨 Detected {len(outliers)} outlier days (IQR method)")
    
    # 3. Weekend vs Weekday Comparison
    weekend_df = spark_df.withColumn("is_weekend", F.col("is_weekend").cast("boolean"))
    box_data = weekend_df.groupBy("is_weekend").agg(
        F.avg("sales_amount_gbp").alias("avg_sales")
    ).toPandas()
    
    plt.figure(figsize=(8, 5))
    sns.barplot(x="is_weekend", y="avg_sales", data=box_data, 
                palette="pastel", hue="is_weekend", legend=False)
    plt.title("Avg Sales: Weekday vs Weekend")
    plt.xlabel("Is Weekend")
    plt.ylabel("Average Sales (GBP)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, "weekday_vs_weekend.png"), dpi=150)
    plt.close()
    
    print(f"📈 Plots saved to {config.PLOTS_DIR}")