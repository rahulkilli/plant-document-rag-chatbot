# Plant Document Assistant

A retrieval-augmented (RAG) chatbot for engineering PDFs: operation manuals,
maintenance procedures, equipment datasheets. Upload a document and ask
questions in plain English. Answers come only from the document, with the
supporting table shown alongside. If the answer isn't in the document, the
bot says so instead of guessing.

**[▶ Try the live demo](https://plant-document-assistant.onrender.com)**
(preloaded with a sample pump-station manual; it runs on a free server that
sleeps when idle, so the first visit can take about a minute to wake it)

![CI](https://github.com/rahulkilli/plant-document-rag-chatbot/actions/workflows/ci.yml/badge.svg)

![Screenshot: answering questions about a pump station manual](docs/screenshot.png)

## Highlights

- **Grounded answers.** The model sees only retrieved passages and is told
  to refuse when they don't contain the answer. Post-generation checks then
  reject answers whose numbers or equipment names don't appear in the source
  text, and retry with a larger model before accepting a refusal.
- **Hybrid retrieval.** Semantic search (BGE embeddings) plus keyword search
  (BM25), re-ranked by a cross-encoder. Duplicate passages (running headers,
  repeated figures) are collapsed so they can't crowd out the real answer.
- **Understands messy questions.** Typos are corrected against the
  document's own vocabulary, compound questions are split into separate
  searches, and follow-ups like *"which of them have VFDs?"* are resolved
  against the previous turn.
- **Reads more than text.** Tables are extracted as structured data, text
  baked into images is recovered with Tesseract OCR, and diagrams are
  captioned by a vision model so they become searchable.
- **Runs on free tiers, in 512 MB of RAM.** Search models run locally on
  ONNX Runtime (no PyTorch, no API). Answers come from a fallback chain of
  free LLM providers (Groq → Gemini → OpenRouter, optional local Ollama). A
  provider that is rate-limited, overloaded or retired is benched for a
  while, and the next one takes over.
- **Built for a public demo.** Cached answers for suggested questions,
  per-visitor rate limits, upload size and page caps, bounded concurrency,
  HTML sanitization, and automatic return to the sample document when idle.

## How it works

```mermaid
flowchart LR
    subgraph Indexing [Indexing an uploaded PDF]
        A[PDF] --> B[PyMuPDF + pdfplumber<br/>text, tables, images]
        B --> C[Tesseract OCR<br/>vision captions]
        C --> D[Chunks]
        D --> E[BGE embeddings]
        D --> F[BM25 index]
    end
    subgraph Answering [Answering a question]
        Q[Question] --> R[Resolve follow-ups<br/>fix typos, split]
        R --> S[Hybrid search<br/>embeddings + BM25]
        S --> T[Cross-encoder<br/>re-rank + dedupe]
        T --> U[LLM with fallback chain]
        U --> V[Verify against<br/>source text]
        V --> W[Answer + evidence table]
    end
    E -.-> S
    F -.-> S
```

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| API | FastAPI (Python 3.11) |
| PDF parsing | PyMuPDF, pdfplumber, Tesseract OCR |
| Retrieval | fastembed (ONNX Runtime): `BAAI/bge-small-en-v1.5` embeddings, `ms-marco-MiniLM-L-6-v2` cross-encoder; `rank-bm25` |
| Generation | Groq, Google Gemini, OpenRouter (free tiers), optional local Ollama |
| Deployment | Docker on Render (free tier), redeployed on every push; GitHub Actions CI |

## Run it locally

You need Python 3.10+, Node.js 20.19+, and a free [Groq API key](https://console.groq.com/keys).
[Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) is optional (for OCR).

```bash
# Backend
python -m venv venv
venv/Scripts/activate              # Windows; on macOS/Linux: source venv/bin/activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env    # then add your GROQ_API_KEY
cd backend && python app.py             # http://localhost:8000

# Frontend (second terminal)
cd frontend
npm install
npm run dev                             # http://localhost:5173
```

Set `LOAD_SAMPLE=true` in `backend/.env` to start with the sample manual
loaded. On Windows, `setup.bat` then `start_app.bat` do all of the above.

Or run the same container the live demo uses:

```bash
docker build -t plant-doc-assistant .
docker run -p 7860:7860 -e GROQ_API_KEY=your_key plant-doc-assistant
# open http://localhost:7860
```

The first local start downloads about 150 MB of search models (the Docker
image has them built in).

## Configuration

All settings are environment variables; see [`backend/.env.example`](backend/.env.example).

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | **Required.** Primary answer models. |
| `GEMINI_API_KEY` | Recommended. Fallback with its own daily quota. |
| `OPENROUTER_API_KEY` | Recommended. More fallbacks, plus captioning diagrams in uploads. |
| `DEMO_MODE` | `true` in the Docker image: sample document, answer cache, rate limits, upload caps. |
| `LOAD_SAMPLE` | Preload the sample document without the other demo limits. |
| `MAX_UPLOAD_MB`, `MAX_PAGES` | Upload limits (demo defaults: 10 MB, 30 pages). |
| `ENABLE_PAID_PROVIDERS` | Off by default. Enables Anthropic Claude and Replicate, which are billed. |

## Deploy your own live demo

The demo runs free on [Render](https://render.com) (512 MB RAM, no credit
card), and redeploys on every push to `main`.

1. Sign up at render.com with your GitHub account.
2. Click **New → Blueprint**, choose this repository, and click **Apply**.
   Render reads [`render.yaml`](render.yaml) and asks for the API keys
   (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`).
3. Wait for the first build (about 10 minutes). The app is then live at
   `https://<service-name>.onrender.com`.

A free service sleeps after 15 minutes without visitors. The next visit
wakes it in about a minute, and the page shows a loading message until it's
ready.

To run it on your own Linux server instead, see [`deploy/DEPLOY.md`](deploy/DEPLOY.md)
(systemd + nginx).

## API

| Method | Path | Description |
|---|---|---|
| GET | `/status` | Loaded document, readiness, suggested questions |
| POST | `/process_pdf` | Upload and index a PDF (background job) |
| GET | `/process_progress` | Poll indexing progress |
| POST | `/chat` | Ask a question; returns the updated conversation |
| POST | `/load_sample` | Switch back to the sample document |
| GET | `/image/{id}` | An image extracted from the document |

Interactive docs: `http://localhost:8000/docs`.

## Project structure

```
backend/
  app.py              API routes, demo mode, caching, rate limiting
  chat.py             Question-answering pipeline and answer verification
  search.py           Local embeddings, re-ranking, hybrid retrieval
  llm.py              LLM fallback chain, query rewriting, follow-up resolution
  pdf_extraction.py   PDF → text/table/image chunks
  captioning.py       OCR and vision captions for images
  faq.py              Suggested-question generation
  sample/             Sample manual generator and its precomputed answers
frontend/src/         React app (chat UI, sessions, upload)
deploy/               nginx + systemd config for self-hosting
Dockerfile            Single-container build used by the live demo
render.yaml           Render deployment config
```

## Limitations

- **One document at a time, shared by all visitors.** An upload replaces the
  current document for everyone. In demo mode the sample comes back after 20
  idle minutes, or immediately via *Switch back to the sample manual*.
- **No user accounts.** Chat history is kept in the browser only.
- **Free-tier limits.** Under heavy traffic every provider can be
  rate-limited at once. The bot then says it's busy, while suggested
  questions keep working from the cache.

The sample manual (`backend/sample/`) is fictional, written for this demo.
