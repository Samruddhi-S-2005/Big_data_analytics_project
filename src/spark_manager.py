"""
Spark Session Manager for Big Data Processing in local mode.
Configures PySpark with appropriate JVM parameters for Windows and Java 17/21+.
"""

import os
import sys
import logging
from typing import Optional, Dict, Any

# Ensure proper Java JVM options for PySpark on Java 17/21+
JAVA_OPTS = (
    "--add-opens=java.base/java.lang=ALL-UNNAMED "
    "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
    "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
    "--add-opens=java.base/java.io=ALL-UNNAMED "
    "--add-opens=java.base/java.net=ALL-UNNAMED "
    "--add-opens=java.base/java.nio=ALL-UNNAMED "
    "--add-opens=java.base/java.util=ALL-UNNAMED "
    "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
    "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED "
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
    "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED "
    "--add-opens=java.base/sun.security.action=ALL-UNNAMED "
    "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED "
    "-Djava.security.manager=allow"
)

if "PYSPARK_SUBMIT_ARGS" not in os.environ:
    os.environ["PYSPARK_SUBMIT_ARGS"] = f'--driver-java-options "{JAVA_OPTS}" pyspark-shell'

logger = logging.getLogger(__name__)

_spark_session = None


def get_spark_session(app_name: str = "EV_Intelligence_Analytics"):
    """
    Get or create a local PySpark Session.
    Configured for local single-node Big Data analytics with error isolation.
    """
    global _spark_session
    if _spark_session is not None:
        try:
            # Check if active
            _spark_session.sparkContext.setLogLevel("WARN")
            return _spark_session
        except Exception:
            _spark_session = None

    try:
        from pyspark.sql import SparkSession

        builder = (
            SparkSession.builder
            .appName(app_name)
            .master("local[*]")
            .config("spark.driver.memory", "2g")
            .config("spark.executor.memory", "2g")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.extraJavaOptions", JAVA_OPTS)
        )

        _spark_session = builder.getOrCreate()
        _spark_session.sparkContext.setLogLevel("WARN")
        return _spark_session
    except Exception as e:
        logger.error(f"Failed to initialize PySpark Session: {e}")
        raise RuntimeError(
            f"PySpark initialization error: {e}. "
            "Please ensure Java (JDK 11, 17, or 21) is installed and accessible."
        )


def stop_spark_session():
    """Stop the active Spark session."""
    global _spark_session
    if _spark_session is not None:
        try:
            _spark_session.stop()
        except Exception as e:
            logger.warning(f"Error stopping Spark session: {e}")
        finally:
            _spark_session = None


def inspect_spark_df(df) -> Dict[str, Any]:
    """
    Inspect a Spark DataFrame and return comprehensive metadata:
    row count, column count, schema with data types and nullability.
    """
    total_rows = df.count()
    columns = df.columns
    total_cols = len(columns)

    schema_details = []
    for field in df.schema.fields:
        schema_details.append({
            "name": field.name,
            "type": str(field.dataType),
            "nullable": field.nullable
        })

    return {
        "total_rows": total_rows,
        "total_columns": total_cols,
        "columns": columns,
        "schema": schema_details
    }
