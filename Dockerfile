FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# libgomp1 is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU-only PyTorch first so Linux/Render builds stay small and fast
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0" \
    && pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY ml ./ml
COPY data/processed ./data/processed
COPY docs/benchmarks.json ./docs/benchmarks.json
COPY docs/benchmarks.md ./docs/benchmarks.md

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
