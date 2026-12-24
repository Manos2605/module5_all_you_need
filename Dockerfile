FROM python:3.11-slim

WORKDIR /app

# Version CPU de PyTorch : image beaucoup plus légère.
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY gru_recommender.pt lstm_forecaster.pt ./models/

ENV PORT=8005
ENV MODEL_DIR=/app/models

EXPOSE 8005

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
