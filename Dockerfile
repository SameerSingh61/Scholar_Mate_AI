FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False \
    PADDLE_PDX_CACHE_HOME=/app/data/paddle_cache \
    HF_HOME=/app/data/hf_cache \
    TRANSFORMERS_CACHE=/app/data/hf_cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        libpng16-16 \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY app.py README.md ./
COPY src ./src
COPY frontend ./frontend
COPY data/.gitkeep ./data/.gitkeep
COPY data/uploads/.gitkeep ./data/uploads/.gitkeep
COPY data/chroma_db/.gitkeep ./data/chroma_db/.gitkeep
COPY data/ocr_pages/.gitkeep ./data/ocr_pages/.gitkeep
COPY data/ocr_text/.gitkeep ./data/ocr_text/.gitkeep
COPY data/paddle_cache/.gitkeep ./data/paddle_cache/.gitkeep
COPY data/hf_cache/.gitkeep ./data/hf_cache/.gitkeep

RUN mkdir -p \
    data/uploads \
    data/chroma_db \
    data/ocr_pages \
    data/ocr_text \
    data/paddle_cache \
    data/hf_cache

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
