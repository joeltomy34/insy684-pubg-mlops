FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY simulator/requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .
COPY simulator/locustfile.py .
EXPOSE 8089
CMD ["locust", "-f", "locustfile.py"]
