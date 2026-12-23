"""
PDF extraction — turns a PDF into the chunks/images used by the rest of the
pipeline: heading-aware text segmentation, tables (PyMuPDF + pdfplumber
fallback), raster + vector images (captioned and OCR'd).

Split out of app.py.
"""
import concurrent.futures
import io
import re
import uuid
from collections import Counter
from typing import Dict, List

import fitz  # PyMuPDF
import numpy as np
import pdfplumber
from PIL import Image

from captioning import caption_image_fast, clean_text, ocr_image_text, pil_to_base64
from config import CAPTION_WORKERS, MAX_IMAGES_TO_CAPTION, _NoopProgress


def table_to_markdown(table: list) -> str:
    if not table or len(table) < 1:
        return ""
    cleaned = [[str(c).replace("\n", " ").strip() if c else "" for c in row] for row in table]
    if all(all(c == "" for c in r) for r in cleaned):
        return ""
    header = cleaned[0]
    ncols = len(header)
    md = "| " + " | ".join(header) + " |\n"
    md += "| " + " | ".join(["---"] * ncols) + " |\n"
    for row in cleaned[1:]:
        while len(row) < ncols:
            row.append("")
        md += "| " + " | ".join(row[:ncols]) + " |\n"
    return md.strip()


def merge_rects(rects, gap: float = 35, max_height: float = None, max_width: float = None):
    """Group nearby vector-drawing rects into one bounding box per visual.

    Two rects merge when their gap-expanded boxes intersect. `max_height`/
    `max_width` (in PDF points) additionally cap how large a merge is allowed
    to grow: without this, a stray unrelated vector line far down or across
    the page — a footer rule, a decorative underline, a table border — that
    happens to sit within `gap` of a real diagram's own elements chains the
    merge all the way out to it, producing one bounding box that spans most
    of the page with the real diagram occupying a tiny corner of it (proven
    on a real PDF: 4 small relay-symbol boxes plus an unrelated footer
    element merged into one crop covering ~90% of the page, nearly all of it
    blank). Rejecting a merge that would grow past a sane physical size keeps
    each resulting box one genuine figure instead of one sprawling,
    mostly-empty crop — the rejected element then either merges with
    something else nearby or stays its own separate, tightly-cropped visual.
    """
    if not rects:
        return []
    rects = [fitz.Rect(r) for r in rects]

    def fits(bbox):
        return (max_height is None or bbox.height <= max_height) and \
               (max_width is None or bbox.width <= max_width)

    def merge_pass(items):
        result = []
        for r in items:
            added = False
            expanded_r = r + (-gap, -gap, gap, gap)
            for i, m in enumerate(result):
                expanded_m = m + (-gap, -gap, gap, gap)
                if expanded_r.intersects(expanded_m):
                    candidate = m | r
                    if fits(candidate):
                        result[i] = candidate
                        added = True
                        break
            if not added:
                result.append(r)
        return result

    merged = merge_pass(rects)
    changed = True
    while changed:
        new_merged = merge_pass(merged)
        changed = len(new_merged) != len(merged)
        merged = new_merged
    return merged


def extract_vector_visuals_from_page(page, page_no: int, concept_fn, strip_fn=lambda t: t):
    vector_items = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return vector_items
    rects = []
    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rect = fitz.Rect(rect)
        if rect.width < 40 or rect.height < 30:
            continue
        page_area = page.rect.width * page.rect.height
        rect_area = rect.width * rect.height
        if rect_area > page_area * 0.65:
            continue
        rects.append(rect)
    # Caps a merged visual at 40% of the page's height / 75% of its width —
    # generous room for one real figure, but small enough to stop the merge
    # from chaining out to an unrelated element elsewhere on the page (see
    # merge_rects' docstring for the real case this fixes).
    merged_rects = merge_rects(
        rects, gap=45,
        max_height=page.rect.height * 0.4,
        max_width=page.rect.width * 0.75,
    )
    for rect in merged_rects:
        try:
            crop_rect = rect + (-25, -25, 25, 25)
            crop_rect = crop_rect & page.rect
            if crop_rect.width < 80 or crop_rect.height < 60:
                continue
            page_area = page.rect.width * page.rect.height
            crop_area = crop_rect.width * crop_rect.height
            if crop_area > page_area * 0.55:
                continue
            pix = page.get_pixmap(clip=crop_rect, dpi=200, alpha=False, colorspace=fitz.csRGB)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            if pil_img.width < 80 or pil_img.height < 60:
                continue
            if np.array(pil_img).std() < 3:
                continue
            surrounding_text = strip_fn(page.get_text("text", clip=crop_rect).strip())
            vector_items.append({
                "page": page_no,
                "base64": pil_to_base64(pil_img),
                "caption": f"Vector visual / callout / diagram: {surrounding_text[:300]}",
                "concept": concept_fn(rect.y0),
                "image": pil_img,
            })
        except Exception:
            continue
    return vector_items


# =============================================================
# EXTRACTION  (memory-friendly — processes one page at a time, so memory use
# stays flat regardless of total page count)
# =============================================================
def extract_pdf_comprehensive(path: str, progress=_NoopProgress()):
    all_chunks: List[Dict] = []
    images: List[Dict] = []
    progress(0.05, desc="Opening PDF...")
    doc = fitz.open(path)
    current_concept = "Intro/Overview"
    # A figure is sometimes pushed to the top of the NEXT page by ordinary
    # PDF layout/pagination even though the text that introduces it, and the
    # heading it actually belongs to, are on the PREVIOUS page — e.g.
    # "...as in Figure 8.13 (overleaf)" under "8.6.3 One-way See-through
    # Public Toilets", with a different heading ("8.7 Community Toilets")
    # already introduced right before the page break. Tracked here so that
    # when a heading turns out to have been the last thing near the BOTTOM
    # of its page, the page after it can fall back to the PRIOR heading for
    # any image/text appearing before that page's own first heading.
    concept_before_current = current_concept
    last_heading_near_bottom = False
    # The document's own identity (its title, or — for a resume — the
    # person's name) usually only appears once, at the very top. Once a
    # chunk is split away from that, a reranker sees it in total isolation:
    # "Senior AI/ML Engineer - Some Company, dates" could be about anyone,
    # so a query naming the person scores it as barely relevant even though
    # it's plainly the right chunk to a human reader who has the whole
    # document's context. Captured once, from the very first heading found,
    # and prepended to every chunk's own text below so each chunk carries
    # that identity into embedding/reranking, not just as a display label
    # attached after retrieval has already happened.
    document_title = None
    total_pages = len(doc)

    # Running headers/footers (e.g. "CHAPTER 8: DECENTRALIZED SEWERAGE SYSTEM
    # / Part A: Engineering / 8 - 9") repeat on nearly every page, only the
    # page number differing. The image-caption text below is grabbed from a
    # box around each image, and when an image sits near the top of a page
    # that box catches this boilerplate too — cluttering every caption with
    # the same junk and, once the UI truncates a caption for display, often
    # hiding the real caption entirely behind it. Detect these repeated lines
    # up front (normalizing away digits so "8 - 9" / "8 - 10" count as the
    # same line) and strip them out of every caption. This pre-pass only
    # reads two thin strips (page header/footer bands) per page, so it adds
    # negligible time next to the full per-page processing below.
    _norm_re = re.compile(r"\d+")
    _line_counts = Counter()
    for _pn in range(total_pages):
        _pg = doc[_pn]
        _band_text = (
            _pg.get_text("text", clip=fitz.Rect(0, 0, _pg.rect.width, 70))
            + "\n"
            + _pg.get_text("text", clip=fitz.Rect(0, _pg.rect.height - 40, _pg.rect.width, _pg.rect.height))
        )
        for _line in _band_text.splitlines():
            _line = _line.strip()
            if len(_line) >= 4:
                _line_counts[_norm_re.sub("#", _line)] += 1
    _boilerplate_min_hits = max(3, int(total_pages * 0.25))
    boilerplate_lines = {ln for ln, cnt in _line_counts.items() if cnt >= _boilerplate_min_hits}

    def strip_boilerplate(text: str) -> str:
        if not boilerplate_lines or not text:
            return text
        kept = [
            line for line in text.splitlines()
            if _norm_re.sub("#", line.strip()) not in boilerplate_lines
        ]
        return "\n".join(kept).strip()

    MAX_RASTER_IMAGES_PER_PAGE = 8
    MAX_VECTOR_VISUALS_PER_PAGE = 4
    HARD_IMAGE_CAP = 800

    # Pages where PyMuPDF's find_tables() already found at least one table —
    # the pdfplumber fallback pass below skips these, since re-parsing a page
    # pdfplumber (a much slower engine) has already been covered for is pure
    # wasted time, not extra coverage.
    fitz_table_pages = set()

    for pn in range(total_pages):
        if pn % 5 == 0 or pn == total_pages - 1:
            progress(0.05 + (pn + 1) / total_pages * 0.65,
                     desc=f"Processing Page {pn+1}/{total_pages}...")
        page = doc[pn]

        try:
            tabs = page.find_tables()
            for tab in tabs:
                md = table_to_markdown(tab.extract())
                if len(md) > 20:
                    all_chunks.append({
                        "page": pn + 1, "text": f"### [TABLE DATA]\n{md}",
                        "type": "table", "concept": current_concept,
                    })
                    fitz_table_pages.add(pn + 1)
        except Exception:
            pass

        try:
            blocks = page.get_text("dict", flags=11)["blocks"]
        except Exception:
            blocks = []

        # Previously the whole page's text was concatenated into one blob
        # BEFORE chunking, so heading-position information was lost — every
        # chunk from a page ended up labeled with whatever heading happened
        # to be the LAST one seen on that page, even chunks that actually
        # covered an earlier, different subsection's text. Two adjacent
        # subsections (e.g. "8.2.2 Idle Volumes..." and "8.2.3 Idle
        # Investment...") could land in the very same chunk, both mislabeled
        # under the second heading — so a question about either one pulled
        # the same blended chunk and got a near-duplicate answer, with the
        # wrong figure attached. Segmenting the page at each heading BEFORE
        # word-windowing keeps each subsection's text (and label) separate.
        # A numbered subsection heading ("8.2.3 Idle Investment...") is
        # detected even when it isn't bold/oversized, since not every
        # subsection heading in this kind of document actually renders that
        # way — the bold/size heuristic alone was missing some of them.
        _section_num_re = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\s+[A-Z]")
        page_segments = []
        seg_parts = []
        # A heading that appears near the BOTTOM of a page — e.g. "8.7
        # Community Toilets" as the last line before a page break — was
        # wrongly inherited by an image sitting at the TOP of the NEXT page,
        # even when that image (like Figure 8.13, a public-toilet example
        # under 8.6.3) actually belongs to the section that ended on the
        # previous page. Recording each heading's own vertical position lets
        # images/tables below look up the heading that was actually above
        # them on the page, instead of blindly taking whatever concept the
        # page's text processing happened to end on.
        concept_at_page_start = concept_before_current if last_heading_near_bottom else current_concept
        heading_checkpoints = []
        for b in blocks:
            if b.get("type") == 0:
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        txt = clean_text(span.get("text", ""))
                        if not txt:
                            continue
                        is_heading = (
                            ("bold" in span.get("font", "").lower() or span.get("size", 0) > 12)
                            or _section_num_re.match(txt)
                        ) and len(txt) < 100
                        if is_heading:
                            if seg_parts:
                                page_segments.append((current_concept, " ".join(seg_parts).strip()))
                                seg_parts = []
                            concept_before_current = current_concept
                            current_concept = txt
                            if document_title is None:
                                document_title = txt
                            bbox = span.get("bbox")
                            if bbox:
                                heading_checkpoints.append((bbox[1], txt))
                                last_heading_near_bottom = bbox[1] > page.rect.height * 0.8
                            else:
                                last_heading_near_bottom = False
                        seg_parts.append(txt)
        if seg_parts:
            page_segments.append((current_concept, " ".join(seg_parts).strip()))
        heading_checkpoints.sort(key=lambda hc: hc[0])

        def concept_for_y(y):
            result = concept_at_page_start
            for cy, ctext in heading_checkpoints:
                if cy <= y:
                    result = ctext
                else:
                    break
            return result

        for seg_concept, seg_text in page_segments:
            if len(seg_text) <= 15:
                continue
            words = seg_text.split()
            for i in range(0, len(words), 350):
                chunk_words = words[i: i + 450]
                # The 10-word floor made sense against a whole page's worth
                # of leftover words, but a single subsection segment is
                # often naturally short — a strict floor here would silently
                # drop entire short subsections instead of just a
                # negligible tail.
                if len(chunk_words) < 3:
                    continue
                chunk_text = " ".join(chunk_words)
                # Prepend the document's own identity so this chunk isn't
                # judged by embedding/reranking in total isolation — see the
                # document_title comment above. Skipped when the chunk
                # already opens with it (the chunk the title itself came
                # from), so it isn't duplicated there.
                if document_title and document_title.lower() not in chunk_text[:200].lower():
                    chunk_text = f"[{document_title}] {chunk_text}"
                all_chunks.append({
                    "page": pn + 1, "text": chunk_text,
                    "type": "text", "concept": seg_concept,
                })

        page_img_count = 0
        try:
            for img_info in page.get_images(full=True):
                if page_img_count >= MAX_RASTER_IMAGES_PER_PAGE:
                    break
                if len(images) >= HARD_IMAGE_CAP:
                    break
                xref = img_info[0]
                smask = img_info[1]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.colorspace is None or pix.colorspace.n not in (3,):
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if smask:
                        try:
                            mask_pix = fitz.Pixmap(doc, smask)
                            pix = fitz.Pixmap(pix, mask_pix)
                        except Exception:
                            pass
                    png_bytes = pix.tobytes("png")
                    pil_img = Image.open(io.BytesIO(png_bytes))
                    if pil_img.mode not in ("RGB", "RGBA"):
                        pil_img = pil_img.convert("RGBA" if "A" in pil_img.mode else "RGB")
                except Exception as e:
                    print(f"[IMG decode skip xref={xref}] {e}")
                    continue

                if pil_img.width < 50 or pil_img.height < 50:
                    continue
                check_img = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
                if np.array(check_img).std() < 2:
                    continue

                rects = page.get_image_rects(xref)
                surrounding_text = ""
                if rects:
                    # The 200pt window below the image used to reach several
                    # paragraphs past the actual figure caption on a dense
                    # page — e.g. capturing "...laid at shallow depths..."
                    # from unrelated body text well below Figure 8.4's real
                    # caption. That stray word then made Figure 8.4 rerank as
                    # a near-perfect match for an unrelated "Shallow Sewers"
                    # question. Narrowed to catch just the caption (plus a
                    # short description, if any), not the following prose;
                    # the char cap below is a second safety net for the same
                    # problem on a page with unusually tight line spacing.
                    search_rect = rects[0] + (-50, -20, 50, 90)
                    surrounding_text = strip_boilerplate(page.get_text("text", clip=search_rect).strip())

                images.append({
                    "page": pn + 1,
                    "base64": pil_to_base64(pil_img),
                    "caption": f"Diagram: {surrounding_text[:300]}",
                    "concept": concept_for_y(rects[0].y0) if rects else current_concept,
                    "image": pil_img,
                })
                page_img_count += 1
        except Exception:
            pass

        try:
            if len(images) < HARD_IMAGE_CAP:
                vector_visuals = extract_vector_visuals_from_page(
                    page=page, page_no=pn + 1, concept_fn=concept_for_y, strip_fn=strip_boilerplate
                )
                vv_count = 0
                for vv in vector_visuals:
                    if vv_count >= MAX_VECTOR_VISUALS_PER_PAGE:
                        break
                    if len(images) >= HARD_IMAGE_CAP:
                        break
                    duplicate = False
                    for im in images:
                        if im.get("page") == vv.get("page") and im.get("caption") == vv.get("caption"):
                            duplicate = True
                            break
                    if not duplicate:
                        images.append(vv)
                        vv_count += 1
        except Exception:
            pass

    progress(0.78, desc="Finalizing tables...")
    try:
        with pdfplumber.open(path) as pdf:
            for idx, p in enumerate(pdf.pages):
                if (idx + 1) in fitz_table_pages:
                    continue  # already got a table here via the faster PyMuPDF pass
                for tbl in p.extract_tables() or []:
                    md = table_to_markdown(tbl)
                    if len(md) > 30 and not any(md[:50] in c["text"] for c in all_chunks if c["type"] == "table"):
                        all_chunks.append({
                            "page": idx + 1, "text": f"### [TABLE DATA]\n{md}",
                            "type": "table", "concept": "Appendix",
                        })
    except Exception:
        pass

    def process_image(img_info):
        try:
            cap = caption_image_fast(img_info["image"])
            if cap:
                img_info['caption'] = f"{img_info['caption']} | AI View: {cap}"
        except Exception:
            pass
        # OCR runs alongside captioning in the same worker pool — it's a
        # subprocess call (Tesseract), so it doesn't block other threads. This
        # is what recovers actual numbers/labels from an image-based table or
        # chart, which the caption alone (a one-sentence description) can't.
        try:
            ocr_text = ocr_image_text(img_info["image"])
            if ocr_text:
                img_info['ocr_text'] = ocr_text
        except Exception:
            pass
        return img_info

    if images:
        progress(0.88, desc=f"Captioning up to {MAX_IMAGES_TO_CAPTION} diagrams...")
        images_to_caption = images[:MAX_IMAGES_TO_CAPTION]
        images_not_captioned = images[MAX_IMAGES_TO_CAPTION:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=CAPTION_WORKERS) as executor:
            images_to_caption = list(executor.map(process_image, images_to_caption))
        images = images_to_caption + images_not_captioned
        for im in images:
            chunk_text = f"### [TECHNICAL DIAGRAM]\n{im['caption']}"
            ocr_text = im.get('ocr_text')
            if ocr_text:
                # Indexed as its own labeled section so retrieval/rerank can
                # match on the actual numbers/words the image contains, not
                # just the AI-generated description of it.
                chunk_text += f"\n\n### [TEXT DETECTED IN IMAGE VIA OCR]\n{ocr_text}"
            all_chunks.append({
                "page": im['page'], "text": chunk_text,
                "type": "image_meta", "concept": im['concept'],
            })
            im.pop('image', None)
            # Stable short id so this image can be served from /image/<id>
            # instead of being embedded inline as a 10,000+ character base64
            # string — long inline data: URIs were silently breaking in the
            # frontend's Markdown/HTML parsing pipeline (empty src attribute).
            im['id'] = uuid.uuid4().hex[:16]

    doc.close()
    progress(1.0, desc="Extraction Complete ✓")
    return all_chunks, images
