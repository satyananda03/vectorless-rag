"""File .json berisi content list siap pakai (mis. hasil ``notion_sync``) → content list.

Tidak ada yang diparse: isinya divalidasi, gambarnya dibawa ke batas VLM seperti figure parser
lain, lalu dipakai apa adanya. PDF penggantinya halaman kosong sebanyak ``page_idx`` terbesar + 1;
tree dibangun dari heading (``text_level``) karena PDF itu tidak punya text layer.
"""
import asyncio
import json
from pathlib import Path

from ..contract import ParseResult
from ..figures import fit_figures
from ..pdf.parser import blank_pdf


def read_content_list(path: Path) -> list[dict]:
    """Content list dari ``path``, divalidasi, bukan dipercaya; ``page_idx`` kosong berarti halaman 0."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"{path.name}: content list harus berupa array of object, bukan {type(data).__name__}")
    for item in data:
        page = item.setdefault("page_idx", 0)
        if not isinstance(page, int) or isinstance(page, bool) or page < 0:
            raise ValueError(f"{path.name}: page_idx harus bilangan bulat >= 0, bukan {page!r}")
    return data


def page_count(content_list: list[dict]) -> int:
    return max((item["page_idx"] for item in content_list), default=0) + 1


async def to_pdf(src: Path, dst: Path) -> None:
    await asyncio.to_thread(lambda: blank_pdf(dst, page_count(read_content_list(src))))


async def parse(src: Path, pdf_path: Path, tmp: Path) -> ParseResult:
    content_list = await asyncio.to_thread(read_content_list, src)
    await asyncio.to_thread(fit_figures, content_list, tmp)
    return ParseResult(content_list, list(range(page_count(content_list))))
