"""
Builds (or loads) the search index for the bundled sample document.

Indexing means PDF extraction + embedding, which takes minutes on a free
hosting tier's fraction of a CPU. The Docker build runs this once, so the
server only has to load a small pickle at startup:

    cd backend && python -m sample.sample_index
"""
import os
import pickle

from config import CACHE_VERSION
from pdf_extraction import extract_pdf_comprehensive
from rank_bm25 import BM25Okapi
from search import embed_texts

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PDF = os.path.join(HERE, "sample_manual.pdf")
SAMPLE_INDEX = os.path.join(HERE, "sample_index.pkl")


def build_index(pdf_path):
    """Extracts a PDF and builds its search index. No LLM calls, apart from
    captioning any images the document contains."""
    chunks, images = extract_pdf_comprehensive(pdf_path)
    texts = [c["text"] for c in chunks]
    embs = embed_texts(texts, input_type="search_document")
    bm25 = BM25Okapi([t.lower().split() for t in texts])
    return chunks, images, embs, bm25


def load_or_build():
    """Returns (chunks, images, embs, bm25) for the sample document, from the
    prebuilt pickle when it matches the current CACHE_VERSION."""
    if os.path.exists(SAMPLE_INDEX):
        try:
            with open(SAMPLE_INDEX, "rb") as f:
                d = pickle.load(f)
            if d.get("version") == CACHE_VERSION:
                return d["chunks"], d["images"], d["embs"], d["bm25"]
        except Exception as e:
            print(f"[SAMPLE] Ignoring unreadable index ({e}); rebuilding.")
    if not os.path.exists(SAMPLE_PDF):
        from sample.make_sample_pdf import main as make_sample_pdf
        make_sample_pdf()
    chunks, images, embs, bm25 = build_index(SAMPLE_PDF)
    try:
        with open(SAMPLE_INDEX, "wb") as f:
            pickle.dump({"version": CACHE_VERSION, "chunks": chunks, "images": images,
                         "embs": embs, "bm25": bm25}, f)
    except OSError:
        pass  # read-only filesystem: fine, just rebuilt next start
    return chunks, images, embs, bm25


if __name__ == "__main__":
    c, i, _, _ = load_or_build()
    print(f"Sample index ready: {len(c)} chunks, {len(i)} images -> {SAMPLE_INDEX}")
