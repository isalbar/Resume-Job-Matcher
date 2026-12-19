FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir --default-timeout=120 --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir --default-timeout=120 -r requirements.txt -r requirements-ml.txt

# Pre-download the embedding model so container startup is fast and offline-ready.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app/ app/
COPY data/ data/
COPY eval/ eval/
COPY tests/ tests/
COPY pyproject.toml .

RUN adduser --disabled-password --gecos "" appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["python", "-m", "app.start"]
