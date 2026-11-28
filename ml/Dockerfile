FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY ml/requirements.txt /app/ml/requirements.txt
RUN pip install --no-cache-dir -r /app/ml/requirements.txt

COPY ml /app/ml

ENV PYTHONUNBUFFERED=1 \
    ML_DATA_DIR=/app/data \
    ML_ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000

CMD ["uvicorn", "ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
