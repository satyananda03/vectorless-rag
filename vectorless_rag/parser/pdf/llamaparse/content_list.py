"""Items LlamaParse → content list, dengan pemetaan yang sama seperti ``amazon_textract/content_list.py``.

==========================================  =====================================
LlamaParse                                  Content list (padanan Textract)
==========================================  =====================================
``heading`` level 1                         ``text``, text_level 1 (LAYOUT_TITLE)
``heading`` level ≥ 2                       ``text``, text_level 2 (LAYOUT_SECTION_HEADER)
``text`` / ``list`` / ``code`` / ``link``   ``text`` (LAYOUT_TEXT / LIST / KEY_VALUE)
``header`` / ``footer``                     ``header`` / ``footer``
``image`` atau bbox label figure            ``image``, crop lokal (LAYOUT_FIGURE)
``table``                                   ``table``, markdown dari ``rows`` (LAYOUT_TABLE)
==========================================  =====================================

LlamaParse tidak memberi caption/footnote tabel (muncul sebagai item ``text`` biasa) dan tidak
menandai sel header, jadi ``table_caption`` / ``table_footnote`` = None dan header tidak di-bold.
"""
import functools
import os
import uuid

from ...figures import is_large_enough, save_for_vlm
from ..amazon_textract.pages import RENDER_DPI, render_page_image
from ..amazon_textract.tables import grid_to_markdown

# Tier cost_effective tidak mengeluarkan item ``image``: logo / foto / diagram keluar sebagai
# ``text`` ("logo: ...") atau ``code`` (mermaid) dengan label bbox ini.
FIGURE_LABELS = {"image", "chart", "seal"}
TEXT_TYPES = {"text", "heading", "list", "code", "link"}
FURNITURE_TYPES = {"header", "footer"}
FIGURE_CROP_PAD_PX = 3
PX_PER_POINT = RENDER_DPI / 72  # bbox LlamaParse dalam point PDF; crop dari render RENDER_DPI


def _plain_text(item: dict) -> str:
    """Teks polos; item bersarang (list, header, footer) digabung spasi seperti ``get_plain_text``."""
    if "items" in item:
        return " ".join(text for text in map(_plain_text, item["items"]) if text)
    return (item.get("value") or item.get("text") or "").strip()


def _is_figure(item: dict) -> bool:
    return item["type"] == "image" or any(box.get("label") in FIGURE_LABELS for box in item.get("bbox") or [])


def _text_item(item: dict, page_idx: int) -> dict | None:
    text = _plain_text(item)
    if not text:
        return None
    result = {"type": "text", "text": text, "page_idx": page_idx}
    if item["type"] == "heading":
        result["text_level"] = 1 if item["level"] == 1 else 2
    return result


def _table_item(item: dict, page_idx: int) -> dict:
    grid = [["" if cell is None else str(cell).replace("|", "/").replace("\n", " ") for cell in row]
            for row in item["rows"]]
    return {
        "type": "table",
        "table_body": grid_to_markdown(grid) if grid else item["md"],
        "table_caption": None,
        "table_footnote": None,
        "page_idx": page_idx,
    }


def _figure_item(item: dict, page: dict, page_image, images_dir: str) -> dict | None:
    """Figure → crop JPEG + item ``image``; None bila tanpa bbox atau terlalu kecil (sama dengan Textract)."""
    boxes = item.get("bbox")
    if not boxes:
        return None
    x0, y0 = min(b["x"] for b in boxes), min(b["y"] for b in boxes)
    x1, y1 = max(b["x"] + b["w"] for b in boxes), max(b["y"] + b["h"] for b in boxes)
    area_ratio = (x1 - x0) * (y1 - y0) / (page["page_width"] * page["page_height"])
    left, top, right, bottom = (v * PX_PER_POINT for v in (x0, y0, x1, y1))
    if not is_large_enough(right - left, bottom - top, area_ratio):
        return None
    image = page_image()
    pad = FIGURE_CROP_PAD_PX
    crop_box = (max(0, left - pad), max(0, top - pad), min(image.width, right + pad), min(image.height, bottom + pad))
    os.makedirs(images_dir, exist_ok=True)
    page_idx = page["page_number"] - 1
    path = save_for_vlm(image.crop(crop_box), os.path.join(images_dir, f"figure_p{page_idx}_{uuid.uuid4().hex[:8]}.jpg"))
    return {
        "type": "image",
        "img_path": os.path.abspath(path),
        "image_caption": None,
        "image_footnote": None,
        "page_idx": page_idx,
    }


def _page_items(page: dict, pdf_path: str, images_dir: str) -> list:
    page_idx = page["page_number"] - 1
    # Render hanya halaman yang punya figure lolos filter; enhance=False: crop tetap berwarna.
    page_image = functools.cache(lambda: render_page_image(pdf_path, page_idx, enhance=False).convert("RGB"))
    items = []
    for item in page["items"]:
        if _is_figure(item):
            result = _figure_item(item, page, page_image, images_dir)
        elif item["type"] == "table":
            result = _table_item(item, page_idx)
        elif item["type"] in FURNITURE_TYPES:
            text = _plain_text(item)
            result = {"type": item["type"], "text": text, "page_idx": page_idx} if text else None
        elif item["type"] in TEXT_TYPES:
            result = _text_item(item, page_idx)
        else:
            result = None
        if result:
            items.append(result)
    return items


def reconstruct_content_list(pages: list[dict], pdf_path: str, images_dir: str) -> list:
    """Items per halaman → content list; ``img_path`` masih file lokal (``router`` meng-host ke S3)."""
    return [item for page in pages for item in _page_items(page, pdf_path, images_dir)]


def text_coverage(page: dict) -> float:
    """Share of a page's area laid out as text or table (header/footer included), like Textract's.

    ponytail: ``VISUAL_TEXT_COVERAGE`` (0.15) was measured on Textract boxes; recalibrate if
    LlamaParse misclassifies photos vs document images.
    """
    boxes = [box for item in page["items"] if not _is_figure(item) for box in item.get("bbox") or []]
    return sum(box["w"] * box["h"] for box in boxes) / (page["page_width"] * page["page_height"])
