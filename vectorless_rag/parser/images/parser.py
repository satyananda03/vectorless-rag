"""Gambar (.jpg/.jpeg/.png) → content list: selalu dibaca parser PDF (OCR), VLM untuk gambar visual.

Gambar dijadikan PDF satu halaman, dibaca seperti dokumen, lalu porsi teksnya menentukan
apakah ia gambar dokumen (scan, screenshot: content list biasa) atau gambar visual (foto,
chart: gambar utuh untuk VLM + kata yang terbaca parser sebagai konteksnya).
"""
import asyncio
from pathlib import Path

from PIL import Image, ImageOps

from ..contract import ParseResult
from ..figures import _flatten, save_for_vlm
from ..pdf.amazon_textract.pages import RENDER_DPI
from ..pdf.parser import read_pdf

IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
# Below this share of the image read as text or table, an image is visual (a photo, a
# chart): Textract would crop a part of it as a figure and drop the rest. Measured on
# Textract layout: document images (scans, screenshots) 34-57%, photos and charts 0-3%.
VISUAL_TEXT_COVERAGE = 0.15


def _upright(img: Image.Image) -> Image.Image:
    """EXIF diterapkan (foto HP tidak sampai miring ke Textract/VLM), mode yang bisa disimpan JPEG."""
    return _flatten(ImageOps.exif_transpose(img))


def image_to_pdf(src: Path, dst: Path) -> None:
    """PDF satu halaman pada ``RENDER_DPI``, jadi render 400 DPI = piksel gambar itu sendiri."""
    with Image.open(src) as img:
        _upright(img).save(dst, "PDF", resolution=RENDER_DPI)


async def to_pdf(src: Path, dst: Path) -> None:
    await asyncio.to_thread(image_to_pdf, src, dst)


def _whole_image(src: Path, tmp: Path) -> dict:
    with Image.open(src) as img:
        path = save_for_vlm(_upright(img), tmp / "whole_image.jpg")
    return {"type": "image", "img_path": str(path.resolve()), "image_caption": None,
            "image_footnote": None, "page_idx": 0}


async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    content_list, coverage = await read_pdf(pdf_path, tmp)
    if coverage[0] < VISUAL_TEXT_COVERAGE:
        # Gambar visual: gambar utuh untuk VLM, diikuti kata yang terbaca parser (crop dan tabel dibuang).
        whole = await asyncio.to_thread(_whole_image, src, tmp)
        content_list = [whole, *(item for item in content_list if item["type"] in ("text", "header", "footer"))]
    return ParseResult(content_list, [0])
