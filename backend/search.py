"""
Document search — embedding, reranking, and the hybrid retrieval that
combines them with keyword (BM25) scoring.

Embeddings and reranking run LOCALLY via sentence-transformers: no external
API, no API key, no rate limit. The two models are downloaded from Hugging
Face on first use and cached locally after that.
"""
import hashlib
import re
import threading

import numpy as np
from rank_bm25 import BM25Okapi

# =============================================================
# LOCAL EMBEDDING + RERANKING
#
# Models were picked by testing, not by reputation: BAAI/bge-reranker-base
# (generally well-regarded) was tested against a real case (does a chunk
# mentioning someone's CURRENT job outrank one mentioning a PAST job for
# "where does X currently work") and got it backwards.
# cross-encoder/ms-marco-MiniLM-L-6-v2 got it right, so that's the one used.
# =============================================================
LOCAL_EMBED_MODEL_NAME = "BAAI/bge-base-en-v1.5"
LOCAL_RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Loaded lazily (on first actual search, not at server startup) and cached
# in these globals for the life of the process — loading takes ~1-2 minutes
# the very first time a model is needed (downloads + loads into memory),
# then is instant on every call after.
_local_embed_model = None
_local_rerank_model = None
# Guards the lazy-load above. Without this, concurrent callers (e.g. several
# FAQ-answerability checks running at once via a ThreadPoolExecutor) can all
# see `_local_embed_model is None` at the same time and each load their own
# copy of the model — measured as 8 separate "[LOCAL] Loading..." loads for
# 8 concurrent threads instead of 1, wasting real time and RAM. The lock
# makes every caller after the first just wait for that one load instead.
_local_embed_lock = threading.Lock()
_local_rerank_lock = threading.Lock()


def _get_local_embed_model():
    global _local_embed_model
    if _local_embed_model is None:
        with _local_embed_lock:
            if _local_embed_model is None:  # re-check: lost the race, not the load
                from sentence_transformers import SentenceTransformer
                print(f"[LOCAL] Loading embedding model {LOCAL_EMBED_MODEL_NAME} "
                      f"(first search only — cached in memory after this)...")
                _local_embed_model = SentenceTransformer(LOCAL_EMBED_MODEL_NAME)
    return _local_embed_model


def _get_local_rerank_model():
    global _local_rerank_model
    if _local_rerank_model is None:
        with _local_rerank_lock:
            if _local_rerank_model is None:  # re-check: lost the race, not the load
                from sentence_transformers import CrossEncoder
                print(f"[LOCAL] Loading rerank model {LOCAL_RERANK_MODEL_NAME} "
                      f"(first search only — cached in memory after this)...")
                _local_rerank_model = CrossEncoder(LOCAL_RERANK_MODEL_NAME)
    return _local_rerank_model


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
        return np.zeros((0, 768), dtype="float32")
    model = _get_local_embed_model()
    if input_type == "search_query":
        texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    vecs = model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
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
    pairs = [[query, doc] for doc in documents]
    raw_scores = model.predict(pairs, show_progress_bar=False)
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
