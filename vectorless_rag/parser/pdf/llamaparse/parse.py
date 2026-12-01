"""Panggilan LlamaParse: PDF → items per halaman → content list."""
import asyncio
from pathlib import Path

from llama_cloud import AsyncLlamaCloud

from ....config import settings
from .content_list import reconstruct_content_list, text_coverage

TIER = "cost_effective"
# ponytail: "latest" ikut rilis terbaru; pin tanggal rilis (mis. "2026-07-24") bila output harus stabil.
VERSION = "latest"
JOB_TIMEOUT_S = 30 * 60  # sama dengan POLL_TIMEOUT_S Textract async


async def parse_items(pdf_path: Path) -> list[dict]:
    """Items per halaman (``expand=["items"]``), urut halaman. Raise bila ada halaman gagal.

    Dokumen digagalkan utuh, sama dengan ``TextractPageError``: melewati halaman diam-diam
    membuat isi dokumen hilang dari RAG padahal statusnya sukses.
    """
    async with AsyncLlamaCloud(api_key=settings.llamaparse_api_key) as client:
        with open(pdf_path, "rb") as f:
            result = await client.parsing.parse(
                tier=TIER, version=VERSION, upload_file=f, expand=["items"], timeout=JOB_TIMEOUT_S,
            )
    pages = sorted(result.model_dump(mode="json")["items"]["pages"], key=lambda p: p["page_number"])
    failed = [p for p in pages if not p["success"]]
    if failed:
        detail = "; ".join(f"halaman {p['page_number']}: {p['error']}" for p in failed)
        raise RuntimeError(f"LlamaParse gagal pada {len(failed)} halaman: {detail}")
    return pages


async def read(pdf_path: Path, tmp: Path) -> tuple[list, list[float]]:
    """PDF → (content list, text coverage per halaman). Crop figure ditulis di ``tmp/images``."""
    pages = await parse_items(pdf_path)
    content_list = await asyncio.to_thread(reconstruct_content_list, pages, str(pdf_path), str(tmp / "images"))
    return content_list, [text_coverage(page) for page in pages]
