"""File .md / .markdown / .txt → PDF berhalaman asli; isinya dibaca dari text layer PDF itu.

Markdown dirender ke HTML lalu ditata ``pymupdf.Story`` ke halaman A4: heading menjadi font
besar, jadi Flash membangun tree-nya seperti PDF biasa. Tidak ada gambar atau scan untuk
dibaca, jadi ``parse`` tidak menambahkan apa pun di atas text layer.
"""
import asyncio
from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt

from ..contract import ParseResult

PAGE = pymupdf.paper_rect("a4")
MARGIN = 54  # pt


def markdown_to_pdf(src: Path, dst: Path) -> None:
    html = MarkdownIt("commonmark").enable("table").render(src.read_text(encoding="utf-8", errors="replace"))
    story = pymupdf.Story(html=html)
    writer = pymupdf.DocumentWriter(str(dst))
    more = True
    while more:  # selalu minimal satu halaman, juga untuk file kosong
        device = writer.begin_page(PAGE)
        more, _ = story.place(PAGE + (MARGIN, MARGIN, -MARGIN, -MARGIN))
        story.draw(device)
        writer.end_page()
    writer.close()


async def to_pdf(src: Path, dst: Path) -> None:
    await asyncio.to_thread(markdown_to_pdf, src, dst)


async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    return ParseResult([], [])
