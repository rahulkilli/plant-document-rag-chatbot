"""
LLM calls — the free-provider fallback chain used for every AI-generated
piece of text in this app (answers, query rewriting, follow-up resolution),
plus the query-understanding helpers that run before search.

Split out of app.py.
"""
import re
import threading
import time

import requests

from config import (
    LLM_PROVIDERS, CLAUDE_MODEL, LOCAL_LLM_TIMEOUT, REASONING_MODELS, anthropic_client,
)

# Provider cooldowns. Free tiers enforce per-minute limits; once a provider
# answers 429 there is no point hitting it again on the very next call (each
# doomed request still costs a network round-trip before falling through).
# A rate-limited provider is skipped until its cooldown expires, and the
# chain moves straight to the next one.
_COOLDOWN_UNTIL = {}
_COOLDOWN_LOCK = threading.Lock()
DEFAULT_COOLDOWN_S = 60.0
MAX_COOLDOWN_S = 3600.0        # a daily quota can be hours from resetting
GONE_COOLDOWN_S = 6 * 3600.0   # model removed / no longer free
CLOUD_TIMEOUT_S = 30           # a free model slower than this is overloaded


def _cooldown_seconds(exc) -> float:
    """Returns how long to bench a provider after `exc`, or 0 for errors
    that don't say anything about the provider's next request."""
    if isinstance(exc, requests.exceptions.Timeout):
        return DEFAULT_COOLDOWN_S
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (401, 402, 403, 404):
        return GONE_COOLDOWN_S    # bad key, now paid, or model removed
    if status is not None and status >= 500:
        return DEFAULT_COOLDOWN_S
    if status != 429:
        return 0.0
    retry_after = resp.headers.get("Retry-After") if resp.headers else None
    try:
        return min(max(float(retry_after), 5.0), MAX_COOLDOWN_S)
    except (TypeError, ValueError):
        return DEFAULT_COOLDOWN_S


def _bench(name: str, seconds: float):
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL[name] = time.time() + seconds


def _is_benched(name: str) -> bool:
    with _COOLDOWN_LOCK:
        return _COOLDOWN_UNTIL.get(name, 0.0) > time.time()


def _chat_completions_call(base_url, api_key, model, messages, max_tokens, temperature, timeout=60):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    if model in REASONING_MODELS:
        # Hidden reasoning tokens count against max_tokens. Without extra
        # headroom a short call (a one-word classification, a rewritten
        # query) can spend its whole budget thinking and return nothing.
        body["max_tokens"] = max_tokens + 1024
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if not content:
        # A 200 response with an empty completion happens occasionally (seen
        # from gpt-oss-120b via Groq) — treated as success before, which let
        # llm_generate() return a blank answer to the user instead of trying
        # the next provider. Raise so the fallback loop below moves on.
        raise RuntimeError(f"{model} returned an empty completion")
    # Some "reasoning" models (seen from a couple of the free fallback
    # models under a complex prompt, though not on a trivial one — so a
    # quick smoke test alone won't catch this) dump their internal
    # scratchpad straight into `content` instead of a real answer, e.g.
    # "We need to extract everything the document says about... The user
    # asks: ...". That's not a clean-vs-reasoning API field split, it's the
    # model narrating its own thought process as the whole response. Treat
    # it the same as an empty completion — reject and let the fallback loop
    # try the next provider — rather than showing the user a scratchpad.
    head = content[:200].lower()
    reasoning_leak_markers = (
        "<think>", "we need to", "let me think", "the user asks",
        "the user wants", "i need to extract", "i need to produce",
    )
    if any(m in head for m in reasoning_leak_markers):
        raise RuntimeError(f"{model} leaked reasoning/scratchpad text instead of a real answer")
    return content

def _claude_generate(messages, max_tokens, temperature, timeout=60):
    """Call Claude via the official Anthropic SDK. `messages` follows the
    OpenAI-style shape used throughout this file (system role inline), so
    system entries are pulled out into Claude's top-level `system` param.

    Claude Opus 5 has no sampling controls (temperature/top_p/top_k were
    removed from the API) — `temperature` is accepted here only to keep this
    function's signature interchangeable with `_chat_completions_call`, and
    is intentionally not forwarded. Lower `temperature` call sites (e.g.
    deterministic answers) still get Claude's default deterministic-leaning
    behavior; higher-temperature call sites (FAQ variety) get less variety on
    Claude than they did on temperature-tunable providers.
    """
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    convo = [m for m in messages if m.get("role") != "system"]
    kwargs = {
        "model": CLAUDE_MODEL,
        "max_tokens": max_tokens,
        "messages": convo,
    }
    if system_parts:
        kwargs["system"] = "\n\n".join(system_parts)
    response = anthropic_client.with_options(timeout=timeout).messages.create(**kwargs)
    content = "".join(b.text for b in response.content if b.type == "text").strip()
    if not content:
        raise RuntimeError(f"{CLAUDE_MODEL} returned an empty completion")
    return content


def llm_generate(messages, max_tokens=700, temperature=0.0, prefer=None):
    """Cloud LLM call with automatic fallback across providers.

    By default (ENABLE_PAID_PROVIDERS unset/false) Claude is skipped entirely
    — anthropic_client is None — and this runs purely on the free-tier chain
    in LLM_PROVIDERS (Groq -> Gemini -> OpenRouter ':free' models).
    Set ENABLE_PAID_PROVIDERS=true in .env to try Claude first.
    Providers with no API key configured are skipped.

    `prefer`: optional provider name (matching the first field of a
    LLM_PROVIDERS entry) to move to the FRONT of the fallback order for this
    call only. Used for modes that must synthesize across many chunks at
    once (a full-document summary, or "everything the document says about
    X") — the default small/fast model is fine for a single-fact lookup,
    but noticeably under-synthesizes when it has to combine a dozen chunks
    into one coherent answer, so those modes reach for a bigger model
    first instead of only as a last-resort fallback.
    """
    last_err = None

    if anthropic_client is not None:
        try:
            return _claude_generate(messages, max_tokens, temperature)
        except Exception as e:
            print(f"[LLM] Claude ({CLAUDE_MODEL}) failed: {e}")
            last_err = e

    providers = LLM_PROVIDERS
    if prefer:
        preferred = [p for p in providers if p[0] == prefer]
        rest = [p for p in providers if p[0] != prefer]
        providers = preferred + rest

    # If every configured provider is benched, try them anyway rather than
    # failing outright: a cooldown is an estimate, and one may have recovered.
    configured = [p for p in providers if p[2]]
    benched_ok = bool(configured) and all(_is_benched(p[0]) for p in configured)

    for name, base_url, api_key, model in providers:
        if not api_key:
            continue
        if not benched_ok and _is_benched(name):
            continue
        try:
            # The local model is much slower than a hosted API, so it gets a
            # far longer timeout than the 60s default.
            timeout = LOCAL_LLM_TIMEOUT if name.startswith("Local") else CLOUD_TIMEOUT_S
            return _chat_completions_call(base_url, api_key, model, messages, max_tokens, temperature, timeout=timeout)
        except Exception as e:
            print(f"[LLM] {name} ({model}) failed: {e}")
            cooldown = _cooldown_seconds(e)
            if cooldown:
                _bench(name, cooldown)
            last_err = e
            continue
    raise RuntimeError(f"All LLM providers failed or are unconfigured. Last error: {last_err}")


def resolve_followup_query(raw_query: str, history):
    """Rewrite a follow-up question that leans on the conversation ("what
    language does SHE speak", "what about the OTHER one") into a standalone
    question that carries its own context — before it ever reaches search or
    the answering step.

    The rest of the pipeline (chat_handler's spell-correction, hybrid_retrieve,
    rewrite_query_for_search, the final answer prompt) intentionally sees only
    a single isolated question with no conversation history at all — that's
    what keeps answers grounded strictly in the document instead of drifting
    on old context. This function is the one deliberate seam where history is
    allowed in, specifically to convert a pronoun/reference into the actual
    name or thing it points to, so everything downstream can keep working the
    same context-free way it already does for every other question.

    Not a hardcoded pronoun list — the LLM reads the last exchange and decides
    what (if anything) the new question refers back to, the same general way
    it resolves "Indian applicant" -> "non-U.S. entity" in the sibling
    function below: a plain-English instruction, not a lookup table.

    Falls back to the raw query untouched on any failure, or when there's no
    prior turn to resolve against (first question in a chat) — this must
    never block the chat from answering.
    """
    if not history:
        return raw_query
    try:
        # Last exchange only (one user turn + one assistant turn) — enough to
        # resolve "she"/"it"/"that" style references without dragging the
        # whole conversation, and its token cost, into every question.
        last_turns = history[-2:]
        convo_str = "\n".join(
            f"{t.get('role', '?').upper()}: {str(t.get('content', ''))[:400]}"
            for t in last_turns
        )
        prompt = (
            "Conversation so far:\n" + convo_str + "\n\n"
            f"New question: {raw_query}\n\n"
            "If the new question uses a pronoun or vague reference (she, he, they, it, "
            "that, the previous one, etc.) pointing at something from the conversation "
            "above, rewrite the new question to stand completely on its own, replacing "
            "the reference with the actual name/thing it refers to. If the new question "
            "is already standalone and doesn't depend on the conversation above, output "
            "it EXACTLY unchanged. Do NOT answer the question — only rewrite it if it "
            "genuinely needs it.\n\n"
            "Output ONLY the question (rewritten or unchanged), nothing else:"
        )
        raw = llm_generate([{"role": "user", "content": prompt}], max_tokens=80, temperature=0.0)
        resolved = (raw or "").strip().strip('"')
        return resolved if 3 <= len(resolved) <= 300 else raw_query
    except Exception as e:
        print(f"[FOLLOWUP RESOLVE] failed, using original query: {e}")
        return raw_query


_REWRITE_TRIGGERS = re.compile(
    r"\b(and|also|plus|or|vs|versus|compare|difference|between"
    r"|wrote|written|author|authored|publish\w*|prepared|version|revision|revised"
    r"|copyright|updated|change ?log|history"
    r"|\w+(ian|ese|ish|ean)|country|nationality|citizen|foreign\w*)\b",
    re.I,
)


def _is_simple_question(q: str) -> bool:
    """True for a short, single question that the rewrite can't improve."""
    words = q.split()
    return (
        len(words) <= 12
        and q.count("?") <= 1
        and q.count(",") == 0
        and not _REWRITE_TRIGGERS.search(q)
    )


def rewrite_query_for_search(raw_query: str):
    """Normalize a possibly informal / typo-laden / compound question into
    1-4 clean, focused search queries — one per distinct thing being asked.

    A question like "if i am indian applicant, what are the forms should i
    submit, what is the percentage of amount does an indin applicant should
    apply" bundles two different lookups (forms to submit; percentage
    amount) into one long, informally-phrased sentence. Searching with that
    whole sentence as one query dilutes both signals — hybrid_retrieve() is
    called once per line returned here instead, and the results are merged,
    so each sub-question gets its own dedicated retrieval pass.

    That same example also exposed a second, separate problem: a formal
    administrative/legal document almost never names individual countries —
    it categorizes by broad status instead ("U.S. entity" vs "non-U.S. /
    international entity"). Searching for "Indian applicant" literally finds
    nothing, even though the document's "non-U.S. entity" rules are exactly
    the answer. An extra rewrite using that likely general category is added
    for this case specifically, alongside (not instead of) the literal one,
    since the literal term is still worth searching for on the chance the
    document does name it directly.

    A third, distinct case: a question about the DOCUMENT ITSELF as an
    object — who wrote/published it, its version/revision, its copyright —
    rather than about the subject matter it covers. Retrieval elsewhere in
    this pipeline is built to find chunks about a named TOPIC; a meta
    question like this has no topic to key on (its own words — "who wrote
    it", "change log" — don't appear in the document, which instead has a
    copyright footer or a "Rights Reserved" line), so it needs its own
    rewrite into the terms such information actually appears under.

    Falls back to the original raw query untouched on any failure (timeout,
    all providers down, empty response) — this must never block the chat
    from answering, it's a retrieval-quality booster, not a requirement.

    Short, single, ordinary questions skip the rewrite entirely: there's
    nothing to split or recategorize, and on free tiers with ~100 requests/
    day per model, one saved call per question is a meaningful share of the
    daily capacity.
    """
    if _is_simple_question(raw_query):
        return [raw_query]
    try:
        prompt = (
            "Rewrite the user's question below into 1 to 3 clean, well-formed search "
            "queries for searching a document — one query per DISTINCT thing being asked. "
            "Fix obvious spelling mistakes.\n\n"
            "SPECIAL CASE 1: if the question names a specific country or nationality (e.g. "
            "'Indian applicant', 'a German company'), ADD ONE MORE query using the general "
            "administrative/legal category a formal document would likely use instead of "
            "naming that country (e.g. 'non-U.S. entity requirements', 'international "
            "entity forms') — formal documents almost always categorize by broad status "
            "like this rather than naming individual countries, so this second phrasing is "
            "often the one that actually matches the text. Keep the literal country-named "
            "query too, in case the document does name it directly.\n\n"
            "SPECIAL CASE 2: if the question asks about the DOCUMENT ITSELF as an object "
            "(who wrote/authored/published it, its version, revision, copyright, when it "
            "was last updated, its own change/revision history) rather than the subject "
            "matter it covers, rewrite it into the terms such information actually appears "
            "under in a real document — e.g. 'copyright all rights reserved', 'published "
            "by prepared by', 'revision date version number' — since the question's own "
            "wording ('who wrote it', 'change log') essentially never appears verbatim.\n\n"
            "If it's really just one simple question with no such case, output just one "
            "line. Do NOT answer the question and do NOT add any information that isn't "
            "implied by the original question — only rewrite it for searching.\n\n"
            f"Question: {raw_query}\n\n"
            "Output ONLY the rewritten query/queries, one per line, nothing else:"
        )
        raw = llm_generate([{"role": "user", "content": prompt}], max_tokens=160, temperature=0.0)
        lines = [l.strip(" -*\t") for l in raw.splitlines() if l.strip()]
        lines = [l for l in lines if 3 <= len(l) <= 300]
        return lines[:4] if lines else [raw_query]
    except Exception as e:
        print(f"[QUERY REWRITE] failed, using original query: {e}")
        return [raw_query]
