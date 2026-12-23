# One container for the whole app: the FastAPI backend also serves the built
# React frontend, on port 7860 (the port Hugging Face Spaces expects).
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

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    DEMO_MODE=true \
    PORT=7860
WORKDIR /home/user/app

# CPU-only PyTorch: the default wheel bundles CUDA libraries (several GB)
# that a CPU-only host never uses.
COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r backend/requirements.txt

# Bake the embedding and rerank models into the image, so a cold start
# doesn't wait on a ~500MB download.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-base-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user backend/ backend/
COPY --chown=user --from=frontend /app/frontend/dist frontend/dist

# Generate the sample document at build time (it isn't committed to git).
RUN python backend/sample/make_sample_pdf.py

WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
