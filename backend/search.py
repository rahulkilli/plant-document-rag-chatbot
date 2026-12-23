"""
Document search — embedding, reranking, and the hybrid retrieval that
combines them with keyword (BM25) scoring.

Embeddings and reranking run LOCALLY via fastembed (ONNX Runtime): no
external API, no API key, no rate limit, and no PyTorch. That keeps the
whole server under ~512MB of RAM, small enough for free hosting tiers. The
two models are downloaded from Hugging Face on first use and cached after
that (the Docker image bakes them in).
"""
import hashlib
import os
import re
import threading

import numpy as np
from rank_bm25 import BM25Okapi

# =============================================================
# LOCAL EMBEDDING + RERANKING
#
# bge-small-en-v1.5: 384-dim embeddings, ~130MB, a quarter of bge-base's
# memory for a small drop in retrieval quality; the cross-encoder reranker
# below recovers most of that by re-scoring the shortlist precisely.
#
# Reranker picked by testing, not by reputation: BAAI/bge-reranker-base
# (generally well-regarded) was tested against a real case (does a chunk
# mentioning someone's CURRENT job outrank one mentioning a PAST job for
# "where does X currently work") and got it backwards. ms-marco-MiniLM-L-6-v2
# got it right, so that's the one used (Xenova's ONNX export of it).
# =============================================================
LOCAL_EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
LOCAL_RERANK_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"
EMBED_DIM = 384
# Where fastembed stores downloaded models. The Docker image sets this so
# the models baked in at build time are found at runtime.
MODEL_CACHE_DIR = os.environ.get("FASTEMBED_CACHE_PATH") or None
# Memory over speed: one inference thread (free hosts give a fraction of a
# CPU anyway) and no pre-allocated ONNX memory arena. Together these keep
# the two models' footprint small enough for a 512MB host.
_ONNX_OPTS = dict(
    cache_dir=MODEL_CACHE_DIR,
    threads=int(os.environ.get("ONNX_THREADS", 1)),
    enable_cpu_mem_arena=False,
)

# Loaded lazily (on first actual search, not at server startup) and cached
# in these globals for the life of the process.
_local_embed_model = None
_local_rerank_model = None
# Guards the lazy-load above, so concurrent first callers load the model
# once instead of each loading their own copy.
_local_embed_lock = threading.Lock()
_local_rerank_lock = threading.Lock()


def _get_local_embed_model():
    global _local_embed_model
    if _local_embed_model is None:
        with _local_embed_lock:
            if _local_embed_model is None:  # re-check: lost the race, not the load
                from fastembed import TextEmbedding
                print(f"[LOCAL] Loading embedding model {LOCAL_EMBED_MODEL_NAME}...")
                _local_embed_model = TextEmbedding(LOCAL_EMBED_MODEL_NAME, **_ONNX_OPTS)
    return _local_embed_model


def _get_local_rerank_model():
    global _local_rerank_model
    if _local_rerank_model is None:
        with _local_rerank_lock:
            if _local_rerank_model is None:  # re-check: lost the race, not the load
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                print(f"[LOCAL] Loading rerank model {LOCAL_RERANK_MODEL_NAME}...")
                _local_rerank_model = TextCrossEncoder(LOCAL_RERANK_MODEL_NAME, **_ONNX_OPTS)
    return _local_rerank_model


def warm_up_models():
    """Loads both models now rather than on the first question."""
    _get_local_embed_model()
    _get_local_rerank_model()


def embed_texts(texts, input_type="search_document"):
    """Embeds texts locally, returning L2-normalized float32 vectors (one row
    per input text, same order).

    input_type is "search_query" for a question or "search_document" for
    chunks being indexed: the BGE model expects an instruction prefix on
    QUERIES only (not on the chunks being searched) for best retrieval
    accuracy.
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype="float32")
    model = _get_local_embed_model()
    if input_type == "search_query":
        texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    # Small batches bound peak memory on a 512MB host.
    vecs = list(model.embed(texts, batch_size=16))
    arr = np.array(vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return arr / norms


def rerank_documents(query, documents):
    """Scores each document against `query` with a local cross-encoder,
    returning scores in 0-1 (higher = more relevant, same order as
    `documents`).

    ms-marco-MiniLM-L-6-v2 outputs raw (unbounded) logits; they're squashed
    through a sigmoid so downstream thresholds (RERANK_FLOOR, the "s > 0.5"
    trust check in chat_handler, hybrid_retrieve's "> 0.01" cutoff) can read
    them as roughly a relevance probability.
    """
    n = len(documents)
    if n == 0:
        return np.zeros(0, dtype="float32")
    model = _get_local_rerank_model()
    raw_scores = list(model.rerank(query, list(documents), batch_size=16))
    scores = 1.0 / (1.0 + np.exp(-np.array(raw_scores, dtype="float32")))
    return scores


# =============================================================
# HYBRID RETRIEVAL
# =============================================================
def text_signature(text: str) -> str:
    """Fingerprint of a chunk's wording, ignoring case, punctuation and
    spacing — two chunks with the same signature say exactly the same thing.

    A document often repeats one piece of content many times (a running
    header, or the same screenshot on every page: one real PLC textbook had
    212 such chunks made of only 29 distinct texts). Copies score identically,
    so without this they fill every one of the limited retrieval slots and
    push out the distinct chunks that actually hold the answer."""
    norm = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()
    return hashlib.md5(norm.encode("utf-8", "ignore")).hexdigest()


def hybrid_retrieve(query: str, chunks, embs: np.ndarray, bm25: BM25Okapi, top_k: int = 20):
    if not chunks or embs is None:
        return []
    q_emb = embed_texts([query], input_type="search_query")
    vs = np.dot(embs, q_emb.T).squeeze()
    if vs.ndim == 0:
        vs = np.array([float(vs)])
    stop_words = {"what", "is", "the", "a", "an", "of", "and", "in", "to", "for", "with", "on", "by", "at"}
    query_tokens = [w for w in query.lower().split() if w not in stop_words]
    bs = np.array(bm25.get_scores(query_tokens), dtype="float32")

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-9) if x.max() > x.min() else np.zeros_like(x)

    scores = 0.6 * normalize(vs) + 0.4 * normalize(bs)
    # Walk the ranking best-first but count each distinct text once, so the
    # top_k candidate slots hold top_k DIFFERENT chunks rather than many
    # copies of the same few (see text_signature). The walk is capped so a
    # pathological, almost entirely duplicated document can't make it scan
    # the whole index.
    ranked = np.argsort(scores)[::-1]
    top_indices, seen_sigs = [], set()
    for i in ranked[: top_k * 40]:
        sig = text_signature(chunks[int(i)]["text"])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        top_indices.append(int(i))
        if len(top_indices) >= top_k:
            break
    candidate_chunks = [chunks[int(i)] for i in top_indices]
    documents = [c["text"][:600] for c in candidate_chunks]
    rerank_scores = rerank_documents(query, documents)
    final_indices = np.argsort(rerank_scores)[::-1]
    sorted_chunks = [candidate_chunks[int(i)] for i in final_indices]
    sorted_scores = [float(rerank_scores[int(i)]) for i in final_indices]
    results = []
    result_scores = []
    for i, chunk in enumerate(sorted_chunks):
        # Rerank scores are 0-1 (see rerank_documents), so the permissive
        # floor is a small positive number.
        #
        # A strict top-6 cutoff drops a genuinely correct chunk when the
        # document has many short, structurally-similar entries competing
        # for the same slots — e.g. a resume's current role scored lower by
        # rerank than several past roles, because a terse one-liner with no
        # surrounding sentence context ("Senior Engineer – Company, City,
        # dates") gives the reranker little to distinguish it by. Widened so
        # chat_handler's own second-pass reranking and keyword fallback get
        # a real shot at chunks rerank alone under-scored, instead of losing
        # them before they're even seen downstream.
        if i < 12 or sorted_scores[i] > 0.01:
            results.append(chunk)
            result_scores.append(sorted_scores[i])
    # The scores are returned alongside the chunks so chat_handler can reuse
    # them instead of re-reranking the same chunks a second time.
    if not results:
        return [sorted_chunks[0]], [sorted_scores[0]]
    return results, result_scores
