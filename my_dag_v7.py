from airflow import DAG
from airflow.providers.google.cloud.operators.bigquery import BigQueryInsertJobOperator
from airflow.operators.python import PythonOperator
from datetime import datetime

from google.cloud import bigquery, storage
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import logging
import json


# Default DAG arguments

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "retries": 1,
}

with DAG(
    dag_id="my_dag_v7",
    default_args=default_args,
    description="ML pipeline with BigQuery + Linear Regression + GCS",
    schedule_interval=None,
    catchup=False,
    tags=["ml", "linearregression", "bikes"],
) as dag:

# Task 1: Extract Data

    extract_data = BigQueryInsertJobOperator(
        task_id="extract_data",
        configuration={
            "query": {
                "query": """
                CREATE OR REPLACE TABLE `smooth-guru-469216-n2.project_dataset.Bikes` AS
                SELECT
                start_station_id,
                EXTRACT(DAYOFWEEK FROM start_date) AS day_of_week,
                EXTRACT(HOUR FROM start_date) AS hour_of_day,
                duration
                FROM `bigquery-public-data.london_bicycles.cycle_hire`
                WHERE duration > 0
                AND duration < 3600
                AND EXTRACT(YEAR FROM start_date) = 2019
                AND EXTRACT(MONTH FROM start_date) = 9
                """,
                "useLegacySql": False,
            }
        },
    )

    # Task 2: Train Model

    def train_model():
        client = bigquery.Client()
        query = "SELECT * FROM `smooth-guru-469216-n2.project_dataset.Bikes`"
        df = client.query(query).to_dataframe()

        # Features & target
        X = df[["day_of_week", "hour_of_day", "start_station_id"]]
        y = df["duration"]

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train Linear Regression model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Save model to GCS
        joblib.dump(model, "/tmp/linear_model.pkl")
        storage.Client().bucket("us-central1-projectenv-3868f135-bucket") \
            .blob("linear_model.pkl") \
            .upload_from_filename("/tmp/linear_model.pkl")

        # Save metrics to GCS
        metrics = {"mse": mse, "r2": r2}
        with open("/tmp/metrics.json", "w") as f:
            json.dump(metrics, f)
        storage.Client().bucket("us-central1-projectenv-3868f135-bucket") \
            .blob("metrics.json") \
            .upload_from_filename("/tmp/metrics.json")

        return metrics

    train_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )


    # Task 3: Notify

    def log_completion(**context):
        metrics = context["ti"].xcom_pull(task_ids="train_model")
        logging.info(f"🎉 Model training complete! Metrics: {metrics}")

    notify_task = PythonOperator(
        task_id="notify",
        python_callable=log_completion,
    )


    # Set task dependencies

    extract_data >> train_task >> notify_task
