"""File office (.docx, .doc, .odt, .rtf, .pptx) → PDF lewat unoserver → jalur PDF.

Tidak ada parser office tersendiri: dokumennya dikonversi lalu dibaca seperti PDF biasa.
``pdf.parse`` mengenali .pptx dari ekstensi ``src``, jadi pptx selalu lewat jalur slide.
"""
import shutil
from pathlib import Path

from ..pdf.parser import parse
from .convert import convert_office_to_pdf

__all__ = ["parse", "to_pdf"]


async def to_pdf(src: Path, dst: Path) -> None:
    """PDF hasil unoserver dipindah ke ``dst``; folder keluaran unoserver dibuang."""
    rendered = Path(await convert_office_to_pdf(str(src)))
    shutil.move(rendered, dst)
    shutil.rmtree(rendered.parent, ignore_errors=True)
