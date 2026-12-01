"""File .pdf → content list.

Dek slide ditranskripsi VLM per slide (``slides``); PDF lainnya dibaca parser ``PARSER_MODULE``
(``amazon_textract`` atau ``llamaparse``), hanya pada halaman yang punya region visual
(``visual_pages``). Halaman lain tetap memakai text layer PDF.
"""
import asyncio
import shutil
from pathlib import Path
import pymupdf
from ...config import settings
from ..contract import ParseResult
from ..figures import is_large_enough
from . import amazon_textract, llamaparse
from .amazon_textract.pages import RENDER_DPI
from .slides.parser import is_slide_deck, parse_slides

async def to_pdf(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)

def blank_pdf(dst: Path, n_pages: int) -> Path:
    """PDF berisi ``n_pages`` halaman kosong: pengganti untuk file yang tidak punya halaman (xlsx, json)."""
    with pymupdf.open() as doc:
        for _ in range(max(1, n_pages)):
            doc.new_page()
        doc.save(dst)
    return dst

def visual_pages(pdf_path) -> list[int]:
    """0-based pages with a visual region the parser would keep (same ``is_large_enough``).

    Only decides which pages to pay the parser for (Textract and LlamaParse both bill per
    page, so a page is the unit); the parser decides what a figure or a table is. Raster images cover
    scans, photos and screenshots; drawing clusters cover vector charts and ruled
    tables. Every other page keeps its original PyPDF2 text.
    ponytail: a table without rules in a digital PDF is missed and keeps PyPDF2 text;
    send every page to the parser if that matters.
    """
    scale = RENDER_DPI / 72
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            page_area = page.rect.width * page.rect.height
            if not page_area:
                continue
            regions = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
            regions += page.cluster_drawings()
            for rect in regions:
                rect = rect & page.rect
                if not rect.is_empty and is_large_enough(
                        rect.width * scale, rect.height * scale,
                        rect.width * rect.height / page_area):
                    pages.append(page.number)
                    break
    return pages

def select_pages(pdf_path: Path, pages: list[int], dst: Path) -> Path:
    """Sub-PDF berisi ``pages`` saja; ``pdf_path`` sendiri bila semua halaman dipilih."""
    with pymupdf.open(pdf_path) as doc:
        if len(pages) == doc.page_count:
            return pdf_path
        doc.select(pages)
        doc.save(dst)
    return dst

READERS = {"textract": amazon_textract.read, "llamaparse": llamaparse.read}

async def read_pdf(pdf_path: Path, tmp: Path) -> tuple[list, list[float]]:
    """Seluruh ``pdf_path`` → (content list, text coverage per halaman) lewat parser ``PARSER_MODULE``.

    Crop figure ditulis di ``tmp/images``.
    """
    return await READERS[settings.parser_module](pdf_path, tmp)

async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    """Dek slide (atau .pptx) → VLM per slide; selain itu parser PDF pada halaman visual saja."""
    if src.suffix.lower() == ".pptx" or await asyncio.to_thread(is_slide_deck, pdf_path):
        content_list = await parse_slides(pdf_path, tmp)  # setiap slide menghasilkan item, atau gagal
        return ParseResult(content_list, sorted({item["page_idx"] for item in content_list}))
    pages = await asyncio.to_thread(visual_pages, pdf_path)
    if not pages:
        return ParseResult([], [])
    source = await asyncio.to_thread(select_pages, pdf_path, pages, tmp / "visual_pages.pdf")
    content_list, _ = await read_pdf(source, tmp)
    for item in content_list:  # sub-PDF 0..k-1 → halaman asli
        item["page_idx"] = pages[item["page_idx"]]
    return ParseResult(content_list, pages)