"""Satu file jenis apa pun → PDF pengganti + ``ParseResult``. ``PARSERS`` memetakan ekstensi ke modulnya.

Alur: ``to_pdf`` (dipanggil saat submit) → ``parse_file`` = ``parse`` modulnya, lalu gambar
di-host ke S3 dan dideskripsikan VLM. Contract modul: ``contract.py``.
"""
import asyncio
import logging
from pathlib import Path
from types import ModuleType

from .. import progress
from ..vlm import describe_figures
from .contract import ParseResult
from .excel import parser as excel
from .figures import host_figures
from .images import parser as images
from .json import parser as json_parser
from .markdown import parser as markdown
from .offices import parser as offices
from .offices.convert import SUPPORTED_EXTENSIONS as OFFICE_EXTENSIONS
from .pdf import parser as pdf

logger = logging.getLogger(__name__)

#: Same wording as hybrid_rag's ``multimodal`` skip.
NO_FIGURES = "Tidak ada gambar/tabel yang perlu dibaca"

PARSERS: dict[str, ModuleType] = {
    "pdf": pdf,
    "xlsx": excel,
    "md": markdown,
    "markdown": markdown,
    "txt": markdown,
    "json": json_parser,
    **{ext: offices for ext in OFFICE_EXTENSIONS},
    **{ext: images for ext in images.IMAGE_EXTENSIONS},
}


def parser_for(path: Path) -> ModuleType | None:
    """Modul parser untuk ekstensi ``path``; None bila tidak didukung."""
    return PARSERS.get(path.suffix.lstrip(".").lower())


async def to_pdf(src: Path, dst: Path) -> None:
    await parser_for(src).to_pdf(src, dst)


async def parse_file(src: Path, pdf_path: Path, tmp: Path, doc_name: str) -> ParseResult:
    """Parse ``src`` (PDF penggantinya ``pdf_path``); gambar di-host ke S3 di bawah ``doc_name`` lalu dideskripsikan VLM."""
    logger.info(f"[parse] starting file={src.name}")
    result = await parser_for(src).parse(src, pdf_path, tmp)
    if not result.pages:
        progress.skip("multimodal", NO_FIGURES)
        return result
    progress.stage("multimodal")
    await asyncio.to_thread(host_figures, result.content_list, doc_name)
    await describe_figures(result.content_list)
    logger.info(f"[parse] prepared {len(result.content_list)} items from file={src.name}")
    return result
