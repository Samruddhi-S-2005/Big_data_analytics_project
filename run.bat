@echo off
title EV Intelligence Analytics - Launch Console
color 0B

echo ==============================================================================
echo        EV BATTERY HEALTH PREDICTION AND CHARGING DEMAND FORECASTING
echo          Big Data Analytics (Apache Spark) ^& Machine Learning Platform
echo ==============================================================================
echo.

:: 1. Check Python Availability
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not detected in your system PATH.
    echo Please install Python 3.11 or compatible from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [OK] Python detected:
python --version
echo.

:: 2. Check Java Availability (Required by Apache Spark)
java -version >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] Java is not detected in your PATH.
    echo Apache Spark requires Java 11, 17, or 21 LTS to execute distributed jobs.
    echo You can download OpenJDK from: https://adoptium.net/
    echo.
) else (
    echo [OK] Java detected for Apache Spark:
    java -version 2>&1 | findstr /i "version"
    echo.
)

:: 3. Configure JVM JVM options for Java 17/21+
set JAVA_OPTS=--add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.lang.invoke=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.io=ALL-UNNAMED --add-opens=java.base/java.net=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.util.concurrent=ALL-UNNAMED -Djava.security.manager=allow
set PYSPARK_SUBMIT_ARGS=--driver-java-options "%JAVA_OPTS%" pyspark-shell

:: 4. Check / Install Requirements
echo [INFO] Checking installed dependencies...
python -c "import streamlit, pyspark, sklearn, pandas, numpy, plotly, joblib" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Installing required dependencies from requirements.txt...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install packages. Retrying with trusted host flags...
        pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
    )
) else (
    echo [OK] All core dependencies verified.
)

echo.
echo ==============================================================================
echo  Launching Streamlit Application...
echo  Local Dashboard URL: http://localhost:8501
echo ==============================================================================
echo.

python -m streamlit run app.py --server.port 8501 --server.headless false

pause
