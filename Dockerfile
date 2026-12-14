# Model servisi: docker build -t mlkit . && docker run -p 8000:8000 -v "$PWD/model:/app/model" mlkit
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLKIT_MODEL_PATH=/app/model/mlkit_model.joblib

COPY . .
RUN pip install . ".[serve]"

EXPOSE 8000
CMD ["uvicorn", "mlkit.serve:app", "--host", "0.0.0.0", "--port", "8000"]
