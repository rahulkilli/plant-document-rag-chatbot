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

import anthropic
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
HF_TOKEN            = os.environ.get("HF_TOKEN", "")
HF_TOKEN_BACKUP     = os.environ.get("HF_TOKEN_BACKUP", "")
# Free tier at aistudio.google.com — genuinely $0, resets DAILY (not monthly
# like Cohere), no card required. One tradeoff to know: Google's terms let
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
anthropic_client = (
    anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    if ANTHROPIC_API_KEY and ENABLE_PAID_PROVIDERS else None
)

# Ordered fallback chain: (provider name, OpenAI-compatible base URL, api key,
# model id). Every entry here is a free-tier option — no billing required.
# Every model id below was verified live against the provider (2026-09) —
# both providers' catalogs and free-tier terms have shifted enough since
# older docs/training data that a guessed model id is likely to 404.
#   - Groq free developer tier, tried first: qwen3.8-27b answers directly at
#     low token budgets; the gpt-oss models are reasoning models that spend
#     some of max_tokens on hidden reasoning before visible output, so they
#     come after (fine for this app's normal max_tokens of 300-1200, just
#     less predictable at very small budgets).
#   - OpenRouter ":free" models next. NOTE: OpenRouter caps free-model usage
#     to a small daily quota unless the account has at least ~$10 balance
#     added (one-time, not spent) — see "free-models-per-day" in their 429
#     body. Requests are still $0 either way, just rate-limited harder
#     without that balance.
#   - HF's router as a last resort.
LLM_PROVIDERS = [
    ("Groq",                 "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "qwen/qwen3.8-27b"),
    ("Groq-gptoss-120b",      "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "openai/gpt-oss-120b"),
    ("Groq-gptoss-20b",       "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "openai/gpt-oss-20b"),
    ("Groq-compound-mini",    "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "groq/compound-mini"),
    # z-ai/glm-5.2:free was dropped — OpenRouter now returns 404 for it
    # ("no longer available for free"), so it was a dead fallback slot.
    ("OpenRouter-Gemma",      "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "google/gemma-4-31b-it:free"),
    ("OpenRouter-Nemotron",   "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "nvidia/nemotron-3-super-120b-a12b:free"),
    ("OpenRouter-NemotronUltra", "https://openrouter.ai/api/v1",  OPENROUTER_API_KEY, "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("OpenRouter-NexN2.5Pro", "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "nex-agi/nex-n2.5-pro:free"),
    # Google AI Studio's free tier exposes an OpenAI-compatible endpoint, so
    # it slots into this same fallback chain with no separate code path.
    # Placed after OpenRouter's free models (which share one small daily
    # quota across all four listed above) as one more independent option —
    # a daily-reset free tier, unlike Cohere's monthly one that keeps
    # getting exhausted.
    ("Gemini-Flash",          "https://generativelanguage.googleapis.com/v1beta/openai", GEMINI_API_KEY, "gemini-3.6-flash"),
    ("HF-router",             "https://router.huggingface.co/v1", HF_TOKEN,           "Qwen/Qwen2.5-72B-Instruct"),
    ("HF-router-backup",      "https://router.huggingface.co/v1", HF_TOKEN_BACKUP,    "Qwen/Qwen2.5-72B-Instruct"),
    # Last resort, and the only entry with NO usage limit: a model running on
    # THIS machine through Ollama's OpenAI-compatible endpoint. Every cloud
    # provider above has a free-tier cap (per-minute and/or per-day); once
    # they are all exhausted or unreachable, questions still get answered
    # here instead of failing. Slower and somewhat less capable than the big
    # hosted models, which is why it sits at the very end of the chain.
    # Ollama ignores the api key, but llm_generate() skips any provider with
    # an empty key, so a placeholder is needed. If Ollama isn't running the
    # call fails fast (connection refused) and the error is reported as usual.
    ("Local-Ollama",          OLLAMA_BASE_URL,                    "ollama",           LOCAL_LLM_MODEL),
]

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

CACHE_VERSION = "v25-local-embed"  # bumped: embeddings now come from a local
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
