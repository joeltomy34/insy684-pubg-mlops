FROM python:3.11-slim
RUN pip install --no-cache-dir mlflow==3.1.4 psycopg2-binary==2.9.13 "SQLAlchemy==2.0.43"
EXPOSE 5000
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri ${MLFLOW_BACKEND_STORE_URI} --artifacts-destination /mlartifacts --serve-artifacts"]
