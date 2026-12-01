"""Gambar (.jpg/.jpeg/.png) → content list: selalu dibaca Textract (OCR), VLM untuk gambar visual.

Gambar dijadikan PDF satu halaman, dibaca seperti dokumen, lalu porsi teksnya menentukan
apakah ia gambar dokumen (scan, screenshot: content list biasa) atau gambar visual (foto,
chart: gambar utuh untuk VLM + kata yang terbaca Textract sebagai konteksnya).
"""
import asyncio
from pathlib import Path

from PIL import Image, ImageOps

from ..contract import ParseResult
from ..figures import _flatten, save_for_vlm
from ..pdf.amazon_textract.blocks import build_block_map, get_children
from ..pdf.amazon_textract.content_list import FURNITURE_LAYOUT_TYPES, LAYOUT_TEXT_TYPES
from ..pdf.amazon_textract.pages import RENDER_DPI
from ..pdf.parser import read_with_textract

IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
# Below this share of the image read as text or table, an image is visual (a photo, a
# chart): Textract would crop a part of it as a figure and drop the rest. Measured on
# Textract layout: document images (scans, screenshots) 34-57%, photos and charts 0-3%.
VISUAL_TEXT_COVERAGE = 0.15
_TEXTUAL_TYPES = LAYOUT_TEXT_TYPES | set(FURNITURE_LAYOUT_TYPES) | {"LAYOUT_TABLE"}


def _upright(img: Image.Image) -> Image.Image:
    """EXIF diterapkan (foto HP tidak sampai miring ke Textract/VLM), mode yang bisa disimpan JPEG."""
    return _flatten(ImageOps.exif_transpose(img))


def image_to_pdf(src: Path, dst: Path) -> None:
    """PDF satu halaman pada ``RENDER_DPI``, jadi render 400 DPI = piksel gambar itu sendiri."""
    with Image.open(src) as img:
        _upright(img).save(dst, "PDF", resolution=RENDER_DPI)


async def to_pdf(src: Path, dst: Path) -> None:
    await asyncio.to_thread(image_to_pdf, src, dst)


def text_coverage(raw_page: dict) -> float:
    """Share of a page's area Textract lays out as text or table (header/footer included)."""
    blocks = raw_page.get("Blocks") or []
    page = next((b for b in blocks if b["BlockType"] == "PAGE"), None)
    if page is None:
        return 0.0
    boxes = [b["Geometry"]["BoundingBox"] for b in get_children(page, build_block_map(blocks))
             if b["BlockType"] in _TEXTUAL_TYPES]
    return sum(box["Width"] * box["Height"] for box in boxes)


def _whole_image(src: Path, tmp: Path) -> dict:
    with Image.open(src) as img:
        path = save_for_vlm(_upright(img), tmp / "whole_image.jpg")
    return {"type": "image", "img_path": str(path.resolve()), "image_caption": None,
            "image_footnote": None, "page_idx": 0}


async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    content_list, raw = await read_with_textract(pdf_path, tmp)
    if text_coverage(raw["pages"][0]) < VISUAL_TEXT_COVERAGE:
        # Gambar visual: gambar utuh untuk VLM, diikuti kata yang terbaca Textract (crop dan tabel dibuang).
        whole = await asyncio.to_thread(_whole_image, src, tmp)
        content_list = [whole, *(item for item in content_list if item["type"] in ("text", "header", "footer"))]
    return ParseResult(content_list, [0])
