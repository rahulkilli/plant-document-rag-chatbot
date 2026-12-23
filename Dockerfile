# One container for the whole app: the FastAPI backend also serves the built
# React frontend. Sized for free hosting tiers (512MB RAM): no PyTorch, ONNX
# search models, everything slow done at build time.
#
#   docker build -t plant-doc-assistant .
#   docker run -p 7860:7860 -e GROQ_API_KEY=... plant-doc-assistant
#   open http://localhost:7860

# ---- Stage 1: build the React frontend ----
FROM node:22-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python backend ----
FROM python:3.11-slim

# Tesseract recovers text baked into images (scanned tables, charts).
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DEMO_MODE=true \
    FASTEMBED_CACHE_PATH=/home/user/app/models \
    # Fewer glibc malloc arenas: noticeably lower memory use for a
    # multi-threaded Python server on a small instance.
    MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --user -r backend/requirements.txt

COPY --chown=user backend/ backend/
COPY --chown=user --from=frontend /app/frontend/dist frontend/dist

WORKDIR /home/user/app/backend
# Bake the two search models (~150MB) into the image, then generate the
# sample manual and index it. Doing this at build time matters on a free
# tier's fraction of a CPU: startup then only loads files.
RUN python -c "from search import warm_up_models; warm_up_models()" \
    && python -m sample.sample_index

# Render (and most hosts) pass the port in $PORT; 7860 is the local default.
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
