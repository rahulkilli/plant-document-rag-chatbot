"""
Image captioning + OCR — describing pictures/diagrams found in a PDF, and
recovering text baked into images (scanned tables, screenshotted charts)
that PyMuPDF/pdfplumber's text layer can't see.

Split out of app.py.
"""
import base64
import io
import re

from PIL import Image, ImageFilter, ImageOps

from config import (
    ENABLE_PAID_PROVIDERS, OPENROUTER_API_KEY, REPLICATE_API_TOKEN,
    REPLICATE_BLIP_VERSION, TESSERACT_AVAILABLE, pytesseract,
)
import requests


def clean_text(text: str) -> str:
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Free vision-capable chat models on OpenRouter, tried in order. Verified live:
# both correctly describe image content at zero cost (":free" tier). This is the
# primary captioning path; Replicate (paid, below) is the last-resort fallback.
CAPTION_VISION_MODELS = [
    ("OpenRouter-Gemma", "google/gemma-4-26b-a4b-it:free"),
    ("OpenRouter-MiniMax", "minimax/minimax-m3:free"),
]


def openrouter_vision_caption(pil_img: Image.Image, timeout=30) -> str:
    """Caption an image via a free OpenRouter vision chat model. Raises on
    total failure so the caller can fall back to Replicate."""
    rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    last_err = None
    for name, model in CAPTION_VISION_MODELS:
        if not OPENROUTER_API_KEY:
            break
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this technical diagram or image in one concise sentence, focused on what it depicts."},
                            {"type": "image_url", "image_url": {"url": data_uri}},
                        ],
                    }],
                    "max_tokens": 60,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if text:
                return text
        except Exception as e:
            print(f"[CAPTION] {name} failed: {e}")
            last_err = e
            continue
    raise RuntimeError(f"All free vision caption models failed or are unconfigured. Last error: {last_err}")


def replicate_caption(pil_img: Image.Image) -> str:
    """Caption an image via Replicate-hosted BLIP. Returns '' on any failure so
    callers can fall back to a generic label."""
    try:
        buf = io.BytesIO()
        rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        rgb.save(buf, format="JPEG", quality=90)
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        resp = requests.post(
            "https://api.replicate.com/v1/predictions",
            headers={
                "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
                "Content-Type": "application/json",
                "Prefer": "wait",
            },
            json={
                "version": REPLICATE_BLIP_VERSION,
                "input": {"image": data_uri, "task": "image_captioning"},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        output = data.get("output", "")
        if isinstance(output, str) and output.strip():
            return clean_text(output.replace("Caption:", ""))
        return ""
    except Exception as e:
        print("[REPLICATE CAPTION ERROR]", e)
        return ""


def pil_to_base64(img: Image.Image, max_px: int = 1200) -> str:
    buf = io.BytesIO()
    has_alpha = (img.mode in ("RGBA", "LA")) or (img.mode == "P" and "transparency" in img.info)

    if has_alpha:
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        out = bg
        fmt_ext = "png"
        out.thumbnail((max_px, max_px), Image.LANCZOS)
        out.save(buf, format="PNG", optimize=True)
    else:
        out = img if img.mode == "RGB" else img.convert("RGB")
        fmt_ext = "jpeg"
        out.thumbnail((max_px, max_px), Image.LANCZOS)
        out.save(buf, format="JPEG", quality=92, optimize=True)

    return f"{fmt_ext}|{base64.b64encode(buf.getvalue()).decode()}"


def caption_image_fast(pil_img: Image.Image) -> str:
    try:
        return clean_text(openrouter_vision_caption(pil_img))
    except Exception as e:
        if not ENABLE_PAID_PROVIDERS:
            # Replicate is billed per prediction — skipped by default so
            # captioning never costs anything; a generic label is used
            # instead (OCR still recovers any real text in the image).
            print(f"[CAPTION] Free vision models failed, no paid fallback (ENABLE_PAID_PROVIDERS=false): {e}")
            return "technical diagram or figure"
        print("[CAPTION] Free vision models failed, trying Replicate:", e)
        caption = replicate_caption(pil_img)
        return caption if caption else "technical diagram or figure"


def _ocr_conf(raw) -> float:
    # Tesseract reports -1 for boxes it didn't classify as text at all;
    # treat anything unparsable the same way rather than letting it crash.
    try:
        return float(raw)
    except (TypeError, ValueError):
        return -1.0


def ocr_image_text(pil_img: Image.Image, min_len: int = 8, min_confidence: int = 40) -> str:
    """Run local Tesseract OCR on an image crop to recover text/numbers that
    are baked into the picture itself — e.g. a scanned or screenshotted table
    or chart, which has no real text layer in the PDF, so PyMuPDF/pdfplumber's
    table extraction never sees it. Returns '' if OCR is unavailable, errors,
    or finds nothing usable (so callers can just skip it)."""
    if not TESSERACT_AVAILABLE:
        return ""
    try:
        rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        # Tesseract's accuracy drops sharply on small crops — upscale so the
        # longer side is at least ~900px before running it.
        if max(rgb.size) < 900:
            scale = 900 / max(rgb.size)
            rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))), Image.LANCZOS)

        # Grayscale + auto-contrast + a mild sharpen measurably improves
        # Tesseract's accuracy on scanned/photographed pages, which tend to
        # be low-contrast or slightly blurry compared to a clean digital
        # screenshot — this is the single biggest lever for scanned-PDF OCR
        # quality, and it's all local/offline (no extra dependency or cost).
        gray = ImageOps.grayscale(rgb)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.SHARPEN)

        # image_to_data (instead of image_to_string) exposes a per-word
        # confidence score, so low-confidence noise — Tesseract's guesses on
        # blurry, rotated, or non-text regions — can be dropped instead of
        # polluting the chunk text that retrieval and the LLM both rely on.
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
        words = [
            w.strip()
            for w, conf in zip(data.get("text", []), data.get("conf", []))
            if w.strip() and _ocr_conf(conf) >= min_confidence
        ]
        text = clean_text(" ".join(words))
        return text if len(text) >= min_len else ""
    except Exception as e:
        print(f"[OCR] failed: {e}")
        return ""
