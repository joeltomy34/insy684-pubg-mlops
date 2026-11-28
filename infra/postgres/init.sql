-- Runs once, on the first start of the postgres container.
-- One database per tool; the monitoring tables are created by the API / monitor (pubg.db).
CREATE DATABASE mlflow;
CREATE DATABASE prefect;
CREATE DATABASE monitoring;
