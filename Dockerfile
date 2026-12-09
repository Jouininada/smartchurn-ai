FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 10 -r requirements-api.txt

COPY src/api.py src/api.py
COPY models/best_model.joblib models/best_model.joblib

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
