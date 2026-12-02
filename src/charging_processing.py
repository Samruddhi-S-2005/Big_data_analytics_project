"""
PySpark EV Charging Demand Processing Pipeline.
Performs Big Data timestamp parsing, session cleaning, feature extraction,
spatial-temporal aggregations, and peak hour detection using Apache Spark.
"""

import time
import os
import pandas as pd
from typing import Dict, Any, Tuple
from src.spark_manager import get_spark_session
from src.database import log_spark_job


def process_charging_data_spark(
    input_file_path: str,
    output_file_path: str = "data/processed/charging/charging_processed.csv"
) -> Dict[str, Any]:
    """
    Executes an end-to-end PySpark data pipeline on raw EV charging session records:
    1. Loads dataset into a Spark DataFrame.
    2. Maps column names to canonical forms (station_id, start_time, energy_kwh, etc.).
    3. Cleans invalid energy records and null timestamps.
    4. Parses timestamps into date, hour (0-23), day of week (1-7), month, is_weekend.
    5. Performs Spark groupBy aggregations: calculates hourly session counts & total energy per station.
    6. Identifies peak charging windows.
    7. Saves the structured time-series data to CSV for ML forecasting.
    8. Logs the job details to SQLite.
    """
    start_time = time.time()
    spark = get_spark_session()

    # Step 1: Read CSV into Spark DataFrame
    abs_input_path = os.path.abspath(input_file_path).replace("\\", "/")
    raw_df = spark.read.option("header", "true").option("inferSchema", "true").csv(abs_input_path)
    initial_count = raw_df.count()
    initial_schema = [f.name for f in raw_df.schema.fields]

    # Clean header names
    for col_name in raw_df.columns:
        clean_name = col_name.strip().lower().replace(" ", "_").replace("-", "_")
        if clean_name != col_name:
            raw_df = raw_df.withColumnRenamed(col_name, clean_name)

    import builtins
    from pyspark.sql.functions import (
        col, when, lit, count, sum as spark_sum, avg, min as spark_min,
        max as spark_max, round as spark_round, to_timestamp,
        date_format, hour, dayofweek, month, year
    )

    cols = raw_df.columns

    # Map station/location aliases
    station_cols = [c for c in ['station_name', 'station', 'location', 'charging_station', 'site_id', 'evse_id'] if c in cols]
    if station_cols and "station_id" not in cols:
        raw_df = raw_df.withColumnRenamed(station_cols[0], "station_id")
    elif "station_id" not in cols:
        raw_df = raw_df.withColumn("station_id", lit("Station_Central"))

    # Map start time
    start_time_cols = [c for c in ['start_date', 'start_datetime', 'session_start', 'connect_time', 'connection_time', 'transaction_date', 'date'] if c in cols]
    if start_time_cols and "start_time" not in cols:
        raw_df = raw_df.withColumnRenamed(start_time_cols[0], "start_time")

    # Map energy
    energy_cols = [c for c in ['energy__kwh_', 'energy_consumed', 'energy_delivered', 'total_kwh', 'kwh', 'energy'] if c in cols]
    if energy_cols and "energy_kwh" not in cols:
        raw_df = raw_df.withColumnRenamed(energy_cols[0], "energy_kwh")

    # Map duration
    duration_cols = [c for c in ['charging_duration_min', 'total_duration_hh_mm_ss', 'duration_hours', 'charging_time_hours', 'session_duration', 'duration'] if c in cols]
    if duration_cols and "duration_minutes" not in cols:
        raw_df = raw_df.withColumnRenamed(duration_cols[0], "duration_minutes")

    # Step 2: Drop duplicates
    no_dup_df = raw_df.dropDuplicates()
    duplicates_removed = initial_count - no_dup_df.count()

    # Step 3: Parse Timestamps
    # Attempt parsing with multiple common timestamp formats
    timestamp_df = no_dup_df.withColumn(
        "parsed_start",
        when(to_timestamp(col("start_time"), "yyyy-MM-dd HH:mm:ss").isNotNull(), to_timestamp(col("start_time"), "yyyy-MM-dd HH:mm:ss"))
        .when(to_timestamp(col("start_time"), "MM/dd/yyyy HH:mm:ss").isNotNull(), to_timestamp(col("start_time"), "MM/dd/yyyy HH:mm:ss"))
        .when(to_timestamp(col("start_time"), "yyyy/MM/dd HH:mm:ss").isNotNull(), to_timestamp(col("start_time"), "yyyy/MM/dd HH:mm:ss"))
        .when(to_timestamp(col("start_time"), "yyyy-MM-dd HH:mm").isNotNull(), to_timestamp(col("start_time"), "yyyy-MM-dd HH:mm"))
        .when(to_timestamp(col("start_time"), "MM/dd/yyyy HH:mm").isNotNull(), to_timestamp(col("start_time"), "MM/dd/yyyy HH:mm"))
        .when(to_timestamp(col("start_time"), "yyyy-MM-dd").isNotNull(), to_timestamp(col("start_time"), "yyyy-MM-dd"))
        .otherwise(to_timestamp(col("start_time")))
    )

    # Filter invalid/null timestamps
    valid_time_df = timestamp_df.filter(col("parsed_start").isNotNull())
    invalid_time_count = no_dup_df.count() - valid_time_df.count()

    # Cast energy to double
    if "energy_kwh" in valid_time_df.columns:
        valid_df = valid_time_df.withColumn("energy_kwh", col("energy_kwh").cast("double"))
        # Drop negative or non-positive energy
        valid_df = valid_df.filter((col("energy_kwh") >= 0.0) & (col("energy_kwh") <= 350.0))
    else:
        valid_df = valid_time_df.withColumn("energy_kwh", lit(15.0))

    if "duration_minutes" in valid_df.columns:
        valid_df = valid_df.withColumn("duration_minutes", col("duration_minutes").cast("double"))
    else:
        valid_df = valid_df.withColumn("duration_minutes", lit(60.0))

    # Step 4: Extract Date & Time Features
    enriched_df = valid_df.withColumn("date", date_format(col("parsed_start"), "yyyy-MM-dd")) \
                          .withColumn("hour", hour(col("parsed_start"))) \
                          .withColumn("day_of_week", dayofweek(col("parsed_start"))) \
                          .withColumn("month", month(col("parsed_start"))) \
                          .withColumn("year", year(col("parsed_start"))) \
                          .withColumn("is_weekend", when(col("day_of_week").isin([1, 7]), 1).otherwise(0))

    # Step 5: Big Data GroupBy Aggregation (Hourly Demand by Station)
    # Aggregates individual charging sessions into hourly time series
    hourly_df = enriched_df.groupBy("station_id", "date", "hour", "day_of_week", "month", "is_weekend").agg(
        count(lit(1)).alias("session_count"),
        spark_round(spark_sum("energy_kwh"), 2).alias("total_energy_kwh"),
        spark_round(avg("duration_minutes"), 2).alias("avg_duration_minutes")
    )

    # Calculate 75th percentile threshold approximation per station to label peak hours
    station_stats = hourly_df.groupBy("station_id").agg(
        spark_round(avg("total_energy_kwh"), 2).alias("station_avg_energy"),
        spark_round(avg("session_count"), 2).alias("station_avg_sessions")
    )

    # Join and flag peak hours (above average + 25%)
    joined_df = hourly_df.join(station_stats, on="station_id", how="left")
    final_df = joined_df.withColumn(
        "is_peak",
        when(col("total_energy_kwh") > (col("station_avg_energy") * 1.25), 1).otherwise(0)
    ).drop("station_avg_energy", "station_avg_sessions")

    # Sort chronologically by date and hour across stations
    final_df = final_df.orderBy("date", "hour", "station_id")

    processed_count = final_df.count()

    # Step 6: Save processed dataset
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    pandas_df = final_df.toPandas()
    pandas_df.to_csv(output_file_path, index=False)

    execution_time = time.time() - start_time

    # Summary aggregations across stations
    station_summary = final_df.groupBy("station_id").agg(
        spark_sum("session_count").alias("total_sessions"),
        spark_round(spark_sum("total_energy_kwh"), 2).alias("total_energy_kwh"),
        spark_round(avg("total_energy_kwh"), 2).alias("avg_hourly_kwh"),
        spark_sum("is_peak").alias("peak_hours_count")
    ).toPandas().to_dict(orient="records")

    transformations = {
        "timestamp_parsing": "Standardized to ISO timestamp format",
        "temporal_features": ["date", "hour (0-23)", "day_of_week (1-7)", "month (1-12)", "is_weekend (0/1)"],
        "hourly_aggregation": "Grouped by station, date, hour to compute total energy and session counts",
        "peak_detection": "Tagged hours exceeding 125% of station average energy demand",
        "invalid_timestamps_filtered": invalid_time_count
    }

    schema_summary = {
        "input_columns": initial_schema,
        "output_columns": final_df.columns,
        "dtypes": dict(final_df.dtypes)
    }

    # Log job into SQLite
    job_id = log_spark_job(
        dataset_type="charging",
        input_file=input_file_path,
        output_file=output_file_path,
        input_rows=initial_count,
        processed_rows=processed_count,
        missing_handled=invalid_time_count,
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
        "missing_handled": invalid_time_count,
        "duplicates_removed": duplicates_removed,
        "execution_time_sec": builtins.round(execution_time, 2),
        "station_summary": station_summary,
        "output_path": output_file_path,
        "schema_summary": schema_summary,
        "transformations": transformations,
        "sample_data": pandas_df.head(10).to_dict(orient="records")
    }
