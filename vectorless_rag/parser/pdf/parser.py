"""File .pdf → content list.

Dek slide ditranskripsi VLM per slide (``slides``); PDF lainnya dibaca Textract, hanya pada
halaman yang punya region visual (``textract_pages``). Halaman lain tetap memakai text layer PDF.
"""
import asyncio
import shutil
from pathlib import Path

import pymupdf

from ..contract import ParseResult
from ..figures import is_large_enough
from .amazon_textract import parse_document_to_json, reconstruct_content_list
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


def textract_pages(pdf_path) -> list[int]:
    """0-based pages with a visual region Textract would keep (same ``is_large_enough``).

    Only decides which pages to pay Textract for (it bills per page, so a page is
    the unit); Textract decides what a figure or a table is. Raster images cover
    scans, photos and screenshots; drawing clusters cover vector charts and ruled
    tables. Every other page keeps its original PyPDF2 text.
    ponytail: a table without rules in a digital PDF is missed and keeps PyPDF2 text;
    send every page to Textract if that matters.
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


async def read_with_textract(pdf_path: Path, tmp: Path) -> tuple[list, dict]:
    """Textract atas seluruh ``pdf_path`` → (content list, raw JSON). Crop figure ditulis di ``tmp/images``."""
    raw = await parse_document_to_json(str(pdf_path), output_file=str(tmp / "raw_parsing_result.json"))
    return await asyncio.to_thread(reconstruct_content_list, raw), raw


async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    """Dek slide (atau .pptx) → VLM per slide; selain itu Textract pada halaman visual saja."""
    if src.suffix.lower() == ".pptx" or await asyncio.to_thread(is_slide_deck, pdf_path):
        content_list = await parse_slides(pdf_path, tmp)  # setiap slide menghasilkan item, atau gagal
        return ParseResult(content_list, sorted({item["page_idx"] for item in content_list}))
    pages = await asyncio.to_thread(textract_pages, pdf_path)
    if not pages:
        return ParseResult([], [])
    source = await asyncio.to_thread(select_pages, pdf_path, pages, tmp / "textract_pages.pdf")
    content_list, _ = await read_with_textract(source, tmp)
    for item in content_list:  # sub-PDF 0..k-1 → halaman asli
        item["page_idx"] = pages[item["page_idx"]]
    return ParseResult(content_list, pages)
