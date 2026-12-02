"""
PySpark Battery Data Processing Pipeline.
Implements Big Data cleaning, transformation, feature engineering, and degradation metrics
using genuine Apache Spark DataFrames in local mode.
"""

import time
import os
import pandas as pd
from typing import Dict, Any, Tuple
from src.spark_manager import get_spark_session, inspect_spark_df
from src.database import log_spark_job


def process_battery_data_spark(
    input_file_path: str,
    output_file_path: str = "data/processed/battery/battery_processed.csv",
    rated_capacity: float = 2.0
) -> Dict[str, Any]:
    """
    Executes a complete PySpark data pipeline on raw battery cycling data:
    1. Loads dataset into a Spark DataFrame.
    2. Inspects original schema.
    3. Handles missing values and nulls.
    4. Removes duplicate records.
    5. Filters physically invalid measurements.
    6. Computes State of Health (SOH %) and degradation metrics.
    7. Calculates summary aggregations per battery cell.
    8. Writes the processed dataset for downstream Machine Learning.
    9. Logs job metrics to SQLite database.
    """
    start_time = time.time()
    spark = get_spark_session()

    # Step 1: Read CSV into Spark DataFrame
    abs_input_path = os.path.abspath(input_file_path).replace("\\", "/")
    raw_df = spark.read.option("header", "true").option("inferSchema", "true").csv(abs_input_path)
    initial_count = raw_df.count()
    initial_schema = [f.name for f in raw_df.schema.fields]

    # Map column names to standard lowercase
    for col_name in raw_df.columns:
        clean_name = col_name.strip().lower().replace(" ", "_").replace("-", "_")
        if clean_name != col_name:
            raw_df = raw_df.withColumnRenamed(col_name, clean_name)

    import builtins
    from pyspark.sql.functions import (
        col, when, lit, count, avg, min as spark_min, max as spark_max,
        stddev, round as spark_round, abs as spark_abs
    )

    # Handle standard alias variations in Spark
    cols = raw_df.columns
    if "battery" in cols and "battery_id" not in cols:
        raw_df = raw_df.withColumnRenamed("battery", "battery_id")
    elif "cell_id" in cols and "battery_id" not in cols:
        raw_df = raw_df.withColumnRenamed("cell_id", "battery_id")
    elif "battery_id" not in cols:
        raw_df = raw_df.withColumn("battery_id", lit("Battery_B0005"))

    if "cycle" in cols and "cycle_number" not in cols:
        raw_df = raw_df.withColumnRenamed("cycle", "cycle_number")
    elif "cycle_index" in cols and "cycle_number" not in cols:
        raw_df = raw_df.withColumnRenamed("cycle_index", "cycle_number")

    if "discharge_capacity" in cols and "capacity" not in cols:
        raw_df = raw_df.withColumnRenamed("discharge_capacity", "capacity")
    elif "measured_capacity" in cols and "capacity" not in cols:
        raw_df = raw_df.withColumnRenamed("measured_capacity", "capacity")

    if "voltage" in cols and "voltage_measured" not in cols:
        raw_df = raw_df.withColumnRenamed("voltage", "voltage_measured")
    if "current" in cols and "current_measured" not in cols:
        raw_df = raw_df.withColumnRenamed("current", "current_measured")
    if "temperature" in cols and "temperature_measured" not in cols:
        raw_df = raw_df.withColumnRenamed("temperature", "temperature_measured")
    if "time" in cols and "discharge_duration" not in cols:
        raw_df = raw_df.withColumnRenamed("time", "discharge_duration")

    # Step 2: Cast numerical columns properly
    numeric_cast_cols = {
        "cycle_number": "int",
        "capacity": "double",
        "voltage_measured": "double",
        "current_measured": "double",
        "temperature_measured": "double",
        "charge_duration": "double",
        "discharge_duration": "double"
    }
    for col_n, cast_t in numeric_cast_cols.items():
        if col_n in raw_df.columns:
            raw_df = raw_df.withColumn(col_n, col(col_n).cast(cast_t))

    # Step 3: Handle duplicates
    no_dup_df = raw_df.dropDuplicates()
    duplicates_removed = initial_count - no_dup_df.count()

    # Step 4: Handle missing values
    # Check nulls before filtering
    null_exprs = [count(when(col(c).isNull(), c)).alias(c) for c in no_dup_df.columns]
    null_counts = no_dup_df.select(null_exprs).collect()[0].asDict()
    missing_handled_count = sum(null_counts.values())

    # Drop records where critical target capacity or cycle is null
    cleaned_df = no_dup_df.na.drop(subset=[c for c in ["capacity", "cycle_number"] if c in no_dup_df.columns])

    # Fill default electrical values if missing
    fill_defaults = {}
    if "voltage_measured" in cleaned_df.columns:
        fill_defaults["voltage_measured"] = 3.7
    if "current_measured" in cleaned_df.columns:
        fill_defaults["current_measured"] = 1.0
    if "temperature_measured" in cleaned_df.columns:
        fill_defaults["temperature_measured"] = 24.0
    if "discharge_duration" in cleaned_df.columns:
        fill_defaults["discharge_duration"] = 3000.0
    if "charge_duration" in cleaned_df.columns:
        fill_defaults["charge_duration"] = 3600.0

    cleaned_df = cleaned_df.na.fill(fill_defaults)

    # Step 5: Filter physically impossible values
    filtered_df = cleaned_df
    if "capacity" in filtered_df.columns:
        filtered_df = filtered_df.filter((col("capacity") > 0.1) & (col("capacity") < 5.0))
    if "cycle_number" in filtered_df.columns:
        filtered_df = filtered_df.filter(col("cycle_number") >= 1)
    if "temperature_measured" in filtered_df.columns:
        filtered_df = filtered_df.filter((col("temperature_measured") >= -10.0) & (col("temperature_measured") <= 85.0))

    # Step 6: Feature Engineering (SOH & Condition)
    # SOH (%) = (Current measured capacity / Initial rated capacity) * 100
    if "capacity" in filtered_df.columns:
        enriched_df = filtered_df.withColumn(
            "soh",
            spark_round((col("capacity") / lit(rated_capacity)) * lit(100.0), 2)
        )
    elif "soh" in filtered_df.columns:
        enriched_df = filtered_df.withColumn("soh", spark_round(col("soh"), 2))
    else:
        # Default nominal fallback
        enriched_df = filtered_df.withColumn("soh", lit(100.0))

    # Battery Condition Categories:
    # Healthy (Good): SOH >= 80% (standard EV first-life retirement threshold)
    # Moderate (Warning): 70% <= SOH < 80%
    # Critical (Degraded): SOH < 70%
    enriched_df = enriched_df.withColumn(
        "condition_category",
        when(col("soh") >= 80.0, "Good (Healthy)")
        .when((col("soh") >= 70.0) & (col("soh") < 80.0), "Moderate (Warning)")
        .otherwise("Critical (Degraded)")
    )

    # Step 7: Spark Aggregation Summaries per Battery
    agg_df = enriched_df.groupBy("battery_id").agg(
        count("cycle_number").alias("total_cycles"),
        spark_round(avg("soh"), 2).alias("avg_soh"),
        spark_round(spark_min("soh"), 2).alias("min_soh"),
        spark_round(spark_max("soh"), 2).alias("max_soh"),
        spark_round(avg("temperature_measured"), 2).alias("avg_temp"),
        spark_round(spark_max("temperature_measured"), 2).alias("max_temp")
    )
    aggregation_summary = [row.asDict() for row in agg_df.collect()]

    processed_count = enriched_df.count()

    # Step 8: Save processed data to CSV
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    # Convert to Pandas for single reliable output CSV (avoids multi-part Hadoop folder on Windows)
    pandas_df = enriched_df.toPandas()
    pandas_df.to_csv(output_file_path, index=False)

    execution_time = time.time() - start_time

    transformations = {
        "columns_standardized": True,
        "soh_calculation_formula": f"(capacity / {rated_capacity}) * 100",
        "condition_thresholds": {
            "Good": ">= 80%",
            "Moderate": "70% - 80%",
            "Critical": "< 70%"
        },
        "filtered_bounds": {
            "capacity": "(0.1, 5.0)",
            "temperature": "(-10, 85) C"
        }
    }

    schema_summary = {
        "input_columns": initial_schema,
        "output_columns": enriched_df.columns,
        "dtypes": dict(enriched_df.dtypes)
    }

    # Log to SQLite
    job_id = log_spark_job(
        dataset_type="battery",
        input_file=input_file_path,
        output_file=output_file_path,
        input_rows=initial_count,
        processed_rows=processed_count,
        missing_handled=missing_handled_count,
        duplicates_removed=duplicates_removed,
        transformations=transformations,
        schema_summary=schema_summary,
        execution_time=execution_time,
        spark_mode="local[*]",
        status="SUCCESS"
    )

    return {
        "job_id": job_id,
        "input_rows": initial_count,
        "processed_rows": processed_count,
        "missing_handled": missing_handled_count,
        "duplicates_removed": duplicates_removed,
        "execution_time_sec": builtins.round(execution_time, 2),
        "aggregation_summary": aggregation_summary,
        "output_path": output_file_path,
        "schema_summary": schema_summary,
        "transformations": transformations,
        "sample_data": pandas_df.head(10).to_dict(orient="records")
    }
