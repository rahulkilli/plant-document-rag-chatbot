"""
Backend API — Multimodal PDF Assistant  (FastAPI version)

Run (dev):    python app.py
              # serves on http://0.0.0.0:8000

Run (prod):   uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
              # IMPORTANT: use 1 worker — ENGINE state (the uploaded PDF's
              # chunks/embeddings/bm25 index) is kept in-process. Multiple
              # workers would not share the uploaded PDF.

Endpoints and request/response shapes are designed for the React frontend
(frontend/) under this project's root.

This file is the thin entrypoint: the FastAPI app, its in-process ENGINE/
PROGRESS state, and the HTTP routes. The actual work lives in sibling
modules — this file used to hold all of it (2600+ lines: config, search,
LLM calls, PDF extraction, and the chat pipeline all in one place), split
apart so each concern is readable on its own:
    config.py         — env/API keys, the LLM fallback chain, constants
    search.py         — embedding + reranking + hybrid retrieval
    llm.py            — the LLM call chain, query rewriting/resolution
    captioning.py      — image captioning + OCR
    pdf_extraction.py — turns a PDF into chunks/images
    faq.py            — the 5 suggested-questions generator
    chat.py           — chat_handler(), the Q&A pipeline itself

Captioning and answer generation run against cloud APIs (Replicate /
OpenRouter / Groq / Gemini / optional Anthropic). Embeddings and
reranking (document search) run LOCALLY via fastembed (ONNX) — no
external API, no rate limit, no monthly cap — see search.embed_texts() /
search.rerank_documents(). They run on ONNX Runtime (fastembed), so the
whole server fits in ~512MB of RAM.

DEMO_MODE=true (set in the Dockerfile) adds what a public free-tier
deployment needs: a preloaded sample document, cached answers, per-visitor
rate limits and upload caps. See the DEMO MODE section below.
"""

import base64
import ctypes
import gc
import json
import os
import pickle
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import defaultdict, deque
from typing import Dict, List, Optional

import pymupdf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

import db  # SQLite Logging Module
from chat import chat_handler
from config import CACHE_VERSION, _NoopProgress
from faq import generate_pdf_faq_questions, keep_answerable_questions
from pdf_extraction import extract_pdf_comprehensive
from sample.sample_index import load_or_build as load_sample_index
from search import embed_texts, warm_up_models

# Log lines include user questions and PDF text; on a Windows console
# (cp1252) one unusual character would raise UnicodeEncodeError mid-request.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


# =============================================================
# DEMO MODE  (public portfolio deployment)
# =============================================================
# DEMO_MODE=true turns on everything a public, free-tier deployment needs:
#   - a bundled sample document is indexed at startup, so visitors can ask
#     questions immediately without uploading anything;
#   - precomputed answers for that document's suggested questions, so the
#     most-clicked questions cost zero LLM calls and still work when every
#     free provider is rate-limited;
#   - per-visitor rate limits and a small upload cap, so one visitor can't
#     exhaust the shared free-tier quotas for everyone else;
#   - after a visitor uploads their own PDF, the sample is restored once the
#     app has been idle for a while, so the next visitor sees it again.
DEMO_MODE = _env_flag("DEMO_MODE")
SAMPLE_ANSWERS = os.path.join(BACKEND_DIR, "sample", "sample_answers.json")
SAMPLE_NAME = "Pump Station O&M Manual (sample)"
SAMPLE_RESTORE_IDLE_S = int(os.environ.get("SAMPLE_RESTORE_IDLE_MIN", 20)) * 60
MAX_PAGES = int(os.environ.get("MAX_PAGES", 30 if DEMO_MODE else 0))  # 0 = unlimited
CHAT_PER_MIN = int(os.environ.get("CHAT_RATE_PER_MIN", 12))
CHAT_PER_DAY = int(os.environ.get("CHAT_RATE_PER_DAY", 150))
UPLOADS_PER_DAY = int(os.environ.get("UPLOAD_RATE_PER_DAY", 3))
# Bounds simultaneous answer generation, so a burst of visitors can't fire
# dozens of parallel LLM calls and trip every provider's per-minute limit.
_CHAT_SLOTS = threading.BoundedSemaphore(int(os.environ.get("MAX_CONCURRENT_CHATS", 3)))

# =============================================================
# ENGINE STATE  (in-process; one PDF loaded at a time)
# =============================================================
ENGINE = {
    "chunks": [],
    "images": [],
    "embs": None,
    "bm25": None,
    "status": "📤 Upload PDF",
    "badge": "⚠️ Pending",
    "faq": ["", "", "", "", ""],
    "doc_id": "",      # "sample" for the bundled demo document, else a job id
    "filename": "",
}
# A second copy of the sample document's index, kept so it can be restored
# instantly (no re-extraction) after a visitor's own upload replaces it.
SAMPLE_ENGINE: Dict = {}
_ENGINE_LOCK = threading.Lock()
_LAST_ACTIVITY = {"ts": time.time()}

# Answers keyed by (doc_id, normalized question). Only standalone questions
# (no chat history) are cached, since a follow-up's meaning depends on it.
ANSWER_CACHE: Dict = {}
_ANSWER_CACHE_MAX = 2000
_ANSWER_CACHE_LOCK = threading.Lock()


def _norm_question(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def _is_cacheable_answer(text: str) -> bool:
    # Never cache failures: a "providers busy" message must not stick.
    return bool(text) and not text.lstrip().startswith(("❌", "⏳", "⚠️"))


def _cache_get(doc_id: str, q: str):
    with _ANSWER_CACHE_LOCK:
        return ANSWER_CACHE.get((doc_id, _norm_question(q)))


def _cache_put(doc_id: str, q: str, answer: str):
    if not _is_cacheable_answer(answer):
        return
    with _ANSWER_CACHE_LOCK:
        if len(ANSWER_CACHE) >= _ANSWER_CACHE_MAX:
            ANSWER_CACHE.pop(next(iter(ANSWER_CACHE)))
        ANSWER_CACHE[(doc_id, _norm_question(q))] = answer

# --------- Background-job progress (for /process_pdf streaming) -----------
# Single-user app, so one shared progress dict is fine.
PROGRESS = {
    "state":     "idle",     # idle | running | done | error
    "percent":   0.0,
    "desc":      "",
    "job_id":    "",
    "filename":  "",
    "started_at": 0.0,
    "result":    None,        # populated when state == "done"
    "error":     None,        # populated when state == "error"
}
_PROGRESS_LOCK = threading.Lock()


def _make_progress_callable():
    """Returns a callable matching the (percent, desc=...) shape used
    throughout extract_pdf_comprehensive — writes into PROGRESS so the
    frontend's poller can show it."""
    def _cb(pct=None, desc=None, **_):
        with _PROGRESS_LOCK:
            if pct is not None:
                try:
                    PROGRESS["percent"] = float(max(0.0, min(1.0, pct)))
                except Exception:
                    pass
            if desc is not None:
                PROGRESS["desc"] = str(desc)
    return _cb


def _build_index(path: str, progress=_NoopProgress()):
    """Extracts a PDF and builds its search index. No LLM calls, apart from
    captioning any images the document contains."""
    chunks, images = extract_pdf_comprehensive(path, progress)
    progress(0.92, desc="Building search index...")
    texts = [c["text"] for c in chunks]
    embs = embed_texts(texts, input_type="search_document")
    bm25 = BM25Okapi([t.lower().split() for t in texts])
    return chunks, images, embs, bm25


def _build_engine_from_pdf(path: str, progress=_NoopProgress()):
    chunks, images, embs, bm25 = _build_index(path, progress)
    try:
        with open("engine_cache.pkl", "wb") as f:
            pickle.dump({
                "version": CACHE_VERSION,
                "chunks": chunks, "images": images, "embs": embs, "bm25": bm25
            }, f)
    except Exception:
        pass

    # Suggested questions are AI-written from document excerpts, so some
    # aren't actually answerable (noisy OCR text especially). Generate extra
    # candidates, then keep only the ones the real answering pipeline can
    # answer — using this very index, so what's suggested is what works.
    progress(0.95, desc="Checking suggested questions...")

    def _can_answer(question):
        hist, _, _ = chat_handler(question, [], chunks, images, embs, bm25, log_chat=False)
        return hist[-1]["content"]

    if DEMO_MODE:
        # The answerability check runs the full pipeline once per candidate
        # (~25 LLM calls per upload). On a shared free-tier deployment that
        # quota is better spent answering visitors' questions.
        questions = generate_pdf_faq_questions(chunks, limit=5)
    else:
        candidates = generate_pdf_faq_questions(chunks, limit=8)
        questions = keep_answerable_questions(candidates, _can_answer, want=5)
    while len(questions) < 5:
        questions.append("")
    return chunks, images, embs, bm25, questions[:5]


def _try_load_cache():
    if not os.path.exists("engine_cache.pkl"):
        return False
    try:
        with open("engine_cache.pkl", "rb") as f:
            d = pickle.load(f)
        if d.get("version") != CACHE_VERSION:
            try:
                os.remove("engine_cache.pkl")
            except Exception:
                pass
            return False
        ENGINE["chunks"] = d["chunks"]
        ENGINE["images"] = d["images"]
        ENGINE["embs"] = d["embs"]
        ENGINE["bm25"] = d["bm25"]
        # Backfill: caches built before the /image/<id> endpoint existed
        # won't have an 'id' on each image. Patch it in here rather than
        # bumping CACHE_VERSION and forcing a full re-upload — the expensive
        # part (embeddings, captions, OCR) is unaffected and worth keeping.
        for im in ENGINE["images"]:
            if not im.get("id"):
                im["id"] = uuid.uuid4().hex[:16]
        ENGINE["status"] = "✅ Engine Ready (Cached)"
        ENGINE["badge"] = "✔️ Active"
        questions = generate_pdf_faq_questions(d["chunks"])
        while len(questions) < 5:
            questions.append("")
        ENGINE["faq"] = questions[:5]
        return True
    except Exception:
        return False


def _release_memory():
    """Returns freed memory to the OS after a big job (PDF extraction).
    glibc otherwise keeps it reserved, and on a 512MB host that reserved
    memory counts against the limit."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not Linux/glibc (e.g. Windows dev machine)


def _activate_engine(eng: Dict):
    with _ENGINE_LOCK:
        ENGINE.update(eng)


def _load_sample_engine():
    """Indexes the bundled sample document and makes it the active one.
    Suggested questions and their answers come from sample_answers.json, so
    startup needs no LLM calls at all."""
    try:
        ENGINE["status"] = "⏳ Loading sample document..."
        t0 = time.time()
        # Loads the index prebuilt by the Docker build; otherwise generates
        # the sample PDF (not committed to git) and indexes it.
        chunks, images, embs, bm25 = load_sample_index()
        # Load the models now, so the first visitor's question doesn't
        # wait for them.
        warm_up_models()
        answers = {}
        if os.path.exists(SAMPLE_ANSWERS):
            with open(SAMPLE_ANSWERS, encoding="utf-8") as f:
                answers = json.load(f)
        faq = list(answers.keys())[:5]
        if len(faq) < 5:
            faq += generate_pdf_faq_questions(chunks, limit=5 - len(faq))
        faq = (faq + [""] * 5)[:5]
        for q, a in answers.items():
            _cache_put("sample", q, a)
        SAMPLE_ENGINE.update({
            "chunks": chunks, "images": images, "embs": embs, "bm25": bm25,
            "status": "✅ Engine Ready (Sample)", "badge": "✔️ Active",
            "faq": faq, "doc_id": "sample", "filename": SAMPLE_NAME,
        })
        _activate_engine(SAMPLE_ENGINE)
        _release_memory()
        print(f"[SAMPLE] Loaded sample document: {len(chunks)} chunks, "
              f"{len(answers)} precomputed answers, {time.time() - t0:.0f}s")
    except Exception:
        traceback.print_exc()
        ENGINE["status"] = "📤 Upload PDF"


def _touch_activity():
    _LAST_ACTIVITY["ts"] = time.time()


def _maybe_restore_sample():
    """In demo mode, swap the sample back in once a visitor's upload has sat
    idle, so the next recruiter to open the link sees the intended demo."""
    if not DEMO_MODE or not SAMPLE_ENGINE or ENGINE.get("doc_id") == "sample":
        return
    with _PROGRESS_LOCK:
        if PROGRESS["state"] == "running":
            return
    if time.time() - _LAST_ACTIVITY["ts"] > SAMPLE_RESTORE_IDLE_S:
        print("[SAMPLE] Idle timeout: restoring sample document.")
        _activate_engine(SAMPLE_ENGINE)


# --------- Per-visitor rate limiting (in-memory, single process) ----------
_HITS = defaultdict(deque)
_HITS_LOCK = threading.Lock()


def _client_ip(request: Request) -> str:
    # Hosting proxies (Render, nginx) put the real client first.
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit(request: Request, bucket: str, limits):
    """`limits`: list of (max_hits, window_seconds). Raises 429 if any is
    exceeded; otherwise records the hit."""
    key = (bucket, _client_ip(request))
    now = time.time()
    longest = max(w for _, w in limits)
    with _HITS_LOCK:
        hits = _HITS[key]
        while hits and now - hits[0] > longest:
            hits.popleft()
        for max_hits, window in limits:
            if max_hits > 0 and sum(1 for t in hits if now - t <= window) >= max_hits:
                wait = "a minute" if window <= 60 else "a while"
                raise HTTPException(
                    status_code=429,
                    detail=f"You're sending requests quickly. This free demo is rate-limited, please try again in {wait}.",
                )
        hits.append(now)


# =============================================================
# FASTAPI APP
# =============================================================
app = FastAPI(title="Plant Document RAG Chatbot API")

# Permissive CORS so the React dev server (and any deployed frontend) can call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Large technical manuals can run to tens of thousands of pages; default to a
# generous 4 GB cap, overridable via MAX_UPLOAD_MB for deployments that need more.
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 10 if DEMO_MODE else 4096))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/process_pdf":
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_UPLOAD_BYTES:
            return JSONResponse(status_code=413, content={
                "detail": f"Uploaded file is too large (limit {MAX_UPLOAD_MB} MB)."})
    return await call_next(request)


def _run_startup_once():
    try:
        db.init_db()
    except Exception:
        pass
    # Deliberately NOT calling _try_load_cache() here — every stop/start of
    # the backend should come up empty (no document loaded, /status reports
    # not-ready), so the frontend shows the upload screen instead of
    # silently resuming whatever PDF was last processed. engine_cache.pkl
    # is still written on upload and still read by dev/debug scripts that
    # want to inspect the last-processed document — it's only the automatic
    # resume-on-startup behavior that's disabled.
    # Self-register PID so the launcher's diagnostic accurately reflects
    # which process is *currently* serving on port 8000. The launcher's
    # Popen-returned PID can drift after manual restarts.
    try:
        pid_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".rag_backend.pid")
        with open(pid_path, "w") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass
    # The exception to the "come up empty" rule above: a public demo (or a
    # local run with LOAD_SAMPLE=true) indexes the bundled sample document in
    # the background, so the server accepts requests immediately while it
    # loads (/status reports ready=false until it's done).
    if _env_flag("LOAD_SAMPLE", default=DEMO_MODE):
        threading.Thread(target=_load_sample_engine, daemon=True).start()


# Run startup work at import time, so it happens whether the app is
# launched via `python app.py` or via `uvicorn app:app`.
_run_startup_once()


@app.get("/status")
def status():
    _maybe_restore_sample()
    return {
        "status": ENGINE["status"],
        "badge": ENGINE["badge"],
        "n_chunks": len(ENGINE["chunks"]),
        "n_images": len(ENGINE["images"]),
        "faq": ENGINE["faq"],
        "ready": ENGINE["embs"] is not None and len(ENGINE["chunks"]) > 0,
        "loading": ENGINE["status"].startswith("⏳"),
        "filename": ENGINE.get("filename", ""),
        "is_sample": ENGINE.get("doc_id") == "sample",
        "sample_available": bool(SAMPLE_ENGINE),
        "demo_mode": DEMO_MODE,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/load_sample")
def load_sample():
    """Switches back to the bundled sample document (instant: its index is
    kept in memory)."""
    if not SAMPLE_ENGINE:
        raise HTTPException(status_code=404, detail="No sample document is loaded on this server.")
    with _PROGRESS_LOCK:
        if PROGRESS["state"] == "running":
            raise HTTPException(status_code=409, detail="A PDF is being processed; try again when it finishes.")
    _activate_engine(SAMPLE_ENGINE)
    _touch_activity()
    return status()


@app.get("/faq")
def faq():
    return {"faq": ENGINE["faq"]}


@app.get("/image/{image_id}")
def get_image(image_id: str):
    """Serves an extracted image by id. Chat answers reference images via
    this endpoint (short URL) instead of embedding them inline as base64
    data: URIs — a large inline data URI (tens of thousands of characters,
    one unbroken "word") was silently breaking in the frontend's Markdown/
    HTML parsing pipeline, resulting in an empty <img src> and no visible
    image, even though the underlying image data was always valid."""
    for im in ENGINE["images"]:
        if im.get("id") == image_id:
            b64_data = im["base64"]
            if "|" in b64_data and len(b64_data.split("|", 1)[0]) <= 5:
                fmt_ext, b64_payload = b64_data.split("|", 1)
            else:
                fmt_ext, b64_payload = "jpeg", b64_data
            raw = base64.b64decode(b64_payload)
            return Response(content=raw, media_type=f"image/{fmt_ext}")
    raise HTTPException(status_code=404, detail="Image not found.")


@app.post("/process_pdf", status_code=202)
def process_pdf(request: Request, file: UploadFile = File(...)):
    """
    Starts PDF processing in a background thread and returns immediately
    with a job id. Use GET /process_progress to poll status.
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="Empty file upload.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Refuse to start a second job while one is already running.
    with _PROGRESS_LOCK:
        if PROGRESS["state"] == "running":
            raise HTTPException(status_code=409, detail="Another PDF is already being processed.")

    if DEMO_MODE:
        _rate_limit(request, "upload", [(UPLOADS_PER_DAY, 86400)])

    # Save the upload to a temp file FIRST (sync), before handing off to the
    # background thread — the UploadFile's underlying SpooledTemporaryFile is
    # closed once the request handler returns. Streamed in chunks (not a
    # single .read()) so a multi-GB PDF doesn't sit fully buffered in RAM.
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
    tmp.close()
    filename = file.filename

    def _discard_tmp():
        try:
            os.remove(tmp.name)
        except OSError:
            pass  # e.g. still locked on Windows; it's in the OS temp dir anyway

    # Reject unreadable or over-long PDFs up front, before any work starts.
    try:
        with pymupdf.open(tmp.name) as _doc:
            n_pages = _doc.page_count
    except Exception:
        _discard_tmp()
        raise HTTPException(status_code=400, detail="That file couldn't be opened as a PDF.")
    if MAX_PAGES and n_pages > MAX_PAGES:
        _discard_tmp()
        raise HTTPException(
            status_code=413,
            detail=f"This demo accepts PDFs up to {MAX_PAGES} pages (yours has {n_pages}).",
        )

    _touch_activity()
    job_id = uuid.uuid4().hex[:12]
    with _PROGRESS_LOCK:
        PROGRESS.update({
            "state":   "running",
            "percent": 0.0,
            "desc":    "Queued...",
            "job_id":  job_id,
            "filename": filename,
            "result":  None,
            "error":   None,
            "started_at": time.time(),
        })

    def _worker():
        try:
            chunks, images, embs, bm25, questions = _build_engine_from_pdf(
                tmp.name, progress=_make_progress_callable()
            )
            _activate_engine({
                "chunks": chunks, "images": images, "embs": embs, "bm25": bm25,
                "status": "✅ Engine Ready", "badge": "✔️ Active",
                "faq": questions, "doc_id": job_id, "filename": filename,
            })
            _touch_activity()
            result = {
                "status": ENGINE["status"],
                "badge":  ENGINE["badge"],
                "n_chunks": len(chunks),
                "n_images": len(images),
                "faq": questions,
                "message": f"✅ **System Initialized!** Indexed {len(chunks)} chunks and {len(images)} visuals.",
            }
            with _PROGRESS_LOCK:
                PROGRESS.update({
                    "state": "done",
                    "percent": 1.0,
                    "desc": "Complete",
                    "result": result,
                })
        except Exception as e:
            traceback.print_exc()
            # A failed upload leaves the previously loaded document (e.g. the
            # sample) in place and working; only flag the engine itself as
            # errored when there was nothing loaded to fall back on.
            if not ENGINE["chunks"]:
                ENGINE["status"] = f"❌ Error: {e}"
                ENGINE["badge"]  = "❌ Error"
            with _PROGRESS_LOCK:
                PROGRESS.update({
                    "state": "error",
                    "desc": f"Error: {e}",
                    "error": str(e),
                })
        finally:
            try:
                os.remove(tmp.name)
            except Exception:
                pass
            _release_memory()

    threading.Thread(target=_worker, daemon=True).start()

    return {"job_id": job_id, "state": "running"}


@app.get("/process_progress")
def process_progress():
    """Returns the current progress for the active (or last completed) job."""
    with _PROGRESS_LOCK:
        # shallow copy so we can return safely without holding the lock
        snap = dict(PROGRESS)
    return snap


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict]] = None


MAX_QUERY_CHARS = 1000

# Greetings, thanks and "what can you do?" aren't questions about the
# document. Sent through retrieval they produce nonsense (search still
# returns the nearest chunks), so they get a direct reply, no LLM call.
_SMALL_TALK_RE = re.compile(
    r"^(hi+|hello+|hey+|hiya|yo|howdy|greetings|good (morning|afternoon|evening|day)"
    r"|thanks?( you)?( so much| a lot)?|thank u|thx|ty|ok(ay)?|cool|great|nice|awesome"
    r"|bye|goodbye|see (you|ya)|help|who are you|what are you|what can you do"
    r"|how does this work|how do (i|you) use (this|you)|what do you do"
    r"|how are you( doing)?)[\s!.?,]*(there|bot|chatbot)?[\s!.?,]*$",
    re.I,
)
_THANKS_RE = re.compile(r"^(thanks?|thank u|thx|ty|ok|okay|cool|great|nice|awesome|bye|goodbye|see)", re.I)


def _small_talk_reply(query: str, eng: Dict) -> Optional[str]:
    if not _SMALL_TALK_RE.match(query.strip()):
        return None
    if _THANKS_RE.match(query.strip()):
        return "You're welcome! Ask me anything else about the document whenever you like."
    name = eng.get("filename") or "the loaded document"
    examples = [q for q in eng.get("faq", []) if q][:3]
    lines = [
        f"👋 Hi! I answer questions about **{name}**, using only what the document "
        "actually says. If something isn't in it, I'll tell you rather than guess.",
        "",
        "You can also attach your own PDF with the **+** button.",
    ]
    if examples:
        lines += ["", "Try asking:"] + [f"- {q}" for q in examples]
    return "\n".join(lines)


_NO_INFO_RE = re.compile(r"^\s*no info(rmation)? in (the )?document\.?\s*$", re.I)


def _friendly_no_info(answer: str, eng: Dict) -> str:
    """The pipeline's bare "No info in document." is correct (it refuses
    rather than guessing) but reads like a malfunction. Explain it."""
    if not _NO_INFO_RE.match(answer or ""):
        return answer
    name = eng.get("filename") or "the loaded document"
    return (f"I couldn't find that in **{name}**. I only answer from the document's "
            "own content, so I won't guess. Try rephrasing, or ask about something "
            "the document covers.")


@app.post("/chat")
def chat(payload: ChatRequest, request: Request):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Field 'query' is required and must be a non-empty string.")
    if len(query) > MAX_QUERY_CHARS:
        raise HTTPException(status_code=400, detail=f"Questions are limited to {MAX_QUERY_CHARS} characters.")
    history = payload.history or []
    _touch_activity()

    # Snapshot the active document once, so a concurrent upload or sample
    # restore can't swap the index out halfway through answering.
    with _ENGINE_LOCK:
        eng = dict(ENGINE)
    doc_id = eng.get("doc_id", "")

    if eng.get("chunks"):
        reply = _small_talk_reply(query, eng)
        if reply:
            new_history = list(history) + [
                {"role": "user", "content": query},
                {"role": "assistant", "content": reply},
            ]
            return {"history": new_history, "n_visuals": 0}

    # Suggested questions are standalone by construction, so they can use
    # the cache even mid-conversation; anything else only without history.
    cacheable = bool(doc_id) and (not history or query in eng.get("faq", []))
    if cacheable:
        cached = _cache_get(doc_id, query)
        if cached:
            new_history = list(history) + [
                {"role": "user", "content": query},
                {"role": "assistant", "content": cached},
            ]
            return {"history": new_history, "n_visuals": 0, "cached": True}

    if DEMO_MODE:
        _rate_limit(request, "chat", [(CHAT_PER_MIN, 60), (CHAT_PER_DAY, 86400)])

    if not _CHAT_SLOTS.acquire(timeout=90):
        raise HTTPException(status_code=503, detail="The demo is busy right now. Please try again in a moment.")
    try:
        new_history, _, rel_imgs = chat_handler(
            query, list(history),
            eng["chunks"], eng["images"], eng["embs"], eng["bm25"],
        )
    finally:
        _CHAT_SLOTS.release()

    if new_history and new_history[-1].get("role") == "assistant":
        new_history[-1]["content"] = _friendly_no_info(new_history[-1]["content"], eng)
    if cacheable and new_history:
        _cache_put(doc_id, query, new_history[-1].get("content", ""))
    return {"history": new_history, "n_visuals": len(rel_imgs)}


@app.post("/reset_chat")
def reset_chat():
    return {"ok": True}


# Serve the built React app from this same server when it exists (the
# Docker image builds it), so the whole demo runs as ONE process on ONE
# port. Mounted last: every API route above takes precedence over it. In
# local development the Vite dev server serves the frontend instead.
FRONTEND_DIST = os.path.join(BACKEND_DIR, "..", "frontend", "dist")
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    # Single-process dev server. For production use uvicorn/gunicorn with 1
    # worker so the ENGINE state is not duplicated across processes.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
