FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install torch==2.15.* --index-url https://download.pytorch.org/whl/cpu
COPY training/requirements.txt training-requirements.txt
RUN pip install -r training-requirements.txt
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .
COPY training ./training
CMD ["python", "-m", "training.serve"]
