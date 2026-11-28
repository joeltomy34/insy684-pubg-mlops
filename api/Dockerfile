FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install torch==2.15.* --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt api-requirements.txt
RUN pip install -r api-requirements.txt
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .
COPY api/app ./app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
