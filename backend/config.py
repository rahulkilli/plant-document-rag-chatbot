"""
Configuration — environment/API keys, the LLM fallback chain, model names,
and other constants shared across the backend.

Split out of app.py (which used to hold everything: config, search, LLM
calls, PDF extraction, and the chat pipeline all in one 2600+ line file) so
each concern lives in its own readable module. Nothing here has side
effects beyond reading .env and constructing the (unused unless explicitly
enabled) Anthropic client — safe to import from anywhere.
"""
import os

from dotenv import load_dotenv

# Local OCR (Tesseract) — recovers text/numbers baked into pictures (a scanned
# table, a chart exported as an image, a screenshotted spec sheet) that
# PyMuPDF/pdfplumber's table extraction can't see because there's no real text
# layer there, only pixels. Optional: the app still runs without it, just
# without that recovery.
try:
    import pytesseract
    _TESSERACT_CMD = os.environ.get("TESSERACT_CMD", "")
    if not _TESSERACT_CMD:
        for _cand in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if os.path.exists(_cand):
                _TESSERACT_CMD = _cand
                break
    if _TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD
    TESSERACT_AVAILABLE = True
except Exception as _e:
    pytesseract = None
    TESSERACT_AVAILABLE = False
    print(f"[OCR] pytesseract/Tesseract not available, OCR disabled: {_e}")

load_dotenv()

GROQ_API_KEY        = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")
# Free tier at aistudio.google.com — genuinely $0, resets daily, no card
# required. One tradeoff to know: Google's terms let
# them use free-tier prompt data to improve their products, unlike their
# paid tier. Fine for this app's normal document Q&A; worth keeping in mind
# since documents processed here can contain real names.
GEMINI_API_KEY      = os.environ.get("GEMINI_API_KEY", "")
REPLICATE_API_TOKEN     = os.environ.get("REPLICATE_API_TOKEN", "")
ANTHROPIC_API_KEY       = os.environ.get("ANTHROPIC_API_KEY", "")

# Local LLM via Ollama (https://ollama.com) — free, no API key, no usage cap.
# Used only as the last link of the fallback chain below. Defaults match a
# stock Ollama install; override in .env if it runs elsewhere or you want a
# different model (any model shown by `ollama list`).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "qwen2.5:latest")
# A 7B model on CPU/small GPU can take minutes for a long answer, unlike the
# 60s that's plenty for a hosted API.
LOCAL_LLM_TIMEOUT = int(os.environ.get("LOCAL_LLM_TIMEOUT", "300"))

# Set ENABLE_PAID_PROVIDERS=true in .env to opt back into Claude (LLM answers)
# and Replicate (image-captioning fallback) — both are metered/billed. Default
# is off, so the whole app runs on genuinely free-tier providers only (Groq's
# free tier, OpenRouter's ":free" models, local embeddings, local
# Tesseract OCR) and never incurs a charge.
ENABLE_PAID_PROVIDERS = os.environ.get("ENABLE_PAID_PROVIDERS", "").strip().lower() in ("1", "true", "yes")

CLAUDE_MODEL = "claude-opus-5"
# Imported only when actually used: the SDK alone costs ~60MB of RAM, which
# matters on a 512MB free host where paid providers are off anyway.
anthropic_client = None
if ANTHROPIC_API_KEY and ENABLE_PAID_PROVIDERS:
    import anthropic
    anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Ordered fallback chain: (provider name, OpenAI-compatible base URL, api key,
# model id). Every entry is a free-tier option, no billing required. Entries
# whose key isn't set are skipped.
#
# Free-tier catalogs change often: every model id below was checked live
# against its provider in December 2026 (models that had started returning
# 404, or 402 "payment required", were removed). Re-check when one starts
# failing: GET /models on each provider lists what's currently available.
#
# Capacity notes (free tiers, Dec 2026):
#   - Groq: 100 requests/DAY per model, 8K tokens/min. Three models, so ~300
#     calls/day in total. gpt-oss models are fastest (<1s) and go first.
#   - Gemini (Google AI Studio): separate daily quota; flash-lite answers in
#     ~3s. Note Google may use free-tier prompts to improve its products.
#   - OpenRouter ":free" models: all share ~50 requests/day per account
#     unless it has a one-time $10 balance, and are often rate-limited
#     upstream at busy times.
#   - gemini-3.6-flash works but often takes 30s+, so it's near the end.
GROQ_URL = "https://api.groq.com/openai/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_PROVIDERS = [
    ("Groq-gptoss-120b",        GROQ_URL,       GROQ_API_KEY,       "openai/gpt-oss-120b"),
    ("Groq-gptoss-20b",         GROQ_URL,       GROQ_API_KEY,       "openai/gpt-oss-20b"),
    ("Groq-qwen",               GROQ_URL,       GROQ_API_KEY,       "qwen/qwen3.8-27b"),
    ("Gemini-FlashLite",        GEMINI_URL,     GEMINI_API_KEY,     "gemini-flash-lite-latest"),
    ("OpenRouter-NemotronSuper", OPENROUTER_URL, OPENROUTER_API_KEY, "nvidia/nemotron-3.5-super-vl:free"),
    ("OpenRouter-Gemma",        OPENROUTER_URL, OPENROUTER_API_KEY, "google/gemma-4-31b-it:free"),
    ("OpenRouter-GLM",          OPENROUTER_URL, OPENROUTER_API_KEY, "z-ai/glm-5.3:free"),
    ("Gemini-Flash",            GEMINI_URL,     GEMINI_API_KEY,     "gemini-3.6-flash"),
]
# Models that "think" before answering: their hidden reasoning counts against
# max_tokens, so a small budget (e.g. a one-word classification) can be used
# up entirely and come back empty. llm.py gives them extra headroom.
REASONING_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b",
                    "nvidia/nemotron-3.5-super-vl:free")

# Optional last resort with NO usage limit: a model running locally through
# Ollama's OpenAI-compatible endpoint. Only added when configured in .env
# (LOCAL_LLM_MODEL or OLLAMA_BASE_URL), so hosted deployments don't waste a
# connection attempt on every call. Ollama ignores the api key, but
# llm_generate() skips providers with an empty key, so a placeholder is used.
if os.environ.get("LOCAL_LLM_MODEL") or os.environ.get("OLLAMA_BASE_URL"):
    LLM_PROVIDERS.append(("Local-Ollama", OLLAMA_BASE_URL, "ollama", LOCAL_LLM_MODEL))

REPLICATE_BLIP_VERSION = "2e1dddc8621f72155f24cf2e0adbde548458d3cab9f00c0139eea840d0ac4746"

MAX_IMAGES_TO_CAPTION = 220
# Captioning is network-bound (one round-trip per image to a vision model), not
# CPU-bound, so raising concurrency here is what actually shortens upload time
# for image-heavy PDFs — 2 workers meant ~50+ sequential round-trips for a
# 100-image document. Raised from 6 to 10 for a further speed-up; caption_
# image_fast() already falls back gracefully (tries the next free model,
# then a generic label) on a rate-limited request, so a higher value here
# trades a few more of those harmless fallbacks for faster uploads, rather
# than risking an outright failure.
CAPTION_WORKERS = 10

CACHE_VERSION = "v27-onnx-pymupdf1"  # v27: PyMuPDF 1.x extraction, bge-small via ONNX (384-dim). v25: embeddings now come from a local
# BGE model instead of Cohere — a completely different vector space at a
# different dimensionality, so an old Cohere-based cache must not be reused
# as-is (np.dot against mismatched dims would error or, worse, silently
# produce garbage similarity scores). Forces one fresh re-upload.


# Lightweight no-op progress callable (replaces Streamlit progress). Lives
# here rather than in app.py or engine.py since every processing-pipeline
# module (search, pdf_extraction) takes a `progress` callable as a parameter
# and needs this as the default.
class _NoopProgress:
    def __call__(self, *args, **kwargs):
        pass
    def __getattr__(self, _):
        return self.__call__
