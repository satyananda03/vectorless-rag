"""Bentuk hasil setiap parser: content list, dan ``ParseResult`` yang membungkusnya.

PageIndex hanya mengindeks PDF, jadi setiap modul parser (``pdf``, ``images``, ``offices``,
``excel``, ``markdown``, ``json``) menyediakan dua fungsi yang sama::

    async def to_pdf(src: Path, dst: Path) -> None
        # PDF pengganti yang diindeks PageIndex: satu halaman per halaman / sheet / gambar.

    async def parse(src: Path, pdf: Path, tmp: Path) -> ParseResult
        # Isi file sebagai content list; file kerja dan crop gambar ditulis di ``tmp``.

``router`` memilih modulnya dari ekstensi, lalu meng-host gambar ke S3 dan meminta VLM
mendeskripsikannya. Aturan yang dijaga setiap parser:

* Item berurutan sesuai urutan baca; ``page_idx`` = halaman 0-based di PDF pengganti.
* Satu item ``text`` per blok layout; heading membawa ``text_level`` (1 = judul, 2 = bagian).
* ``header`` / ``footer`` adalah perabot halaman: tampil di markdown halaman, tidak ikut teks
  summary maupun konteks VLM (keduanya hanya membaca ``type == "text"``).
* ``img_path`` masih file lokal setelah ``parse``; ``router`` menggantinya dengan URL S3.
"""
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

#: Header pembuka halaman sheet xlsx; ``citation.py`` membaca nama sheet kembali dari sini.
SHEET_PREFIX = "Sheet: "


class TextItem(TypedDict):
    type: Literal["text"]
    text: str
    page_idx: int
    text_level: NotRequired[int]


class FurnitureItem(TypedDict):
    type: Literal["header", "footer"]
    text: str
    page_idx: int


class ImageItem(TypedDict):
    type: Literal["image"]
    img_path: str
    image_caption: list[str] | None
    image_footnote: list[str] | None
    page_idx: int
    img_description: NotRequired[str]
    """Ditulis VLM (``vlm.describe_figures``) setelah gambar di-host."""


class TableItem(TypedDict):
    type: Literal["table"]
    table_body: str
    """Tabel sebagai markdown."""
    table_caption: list[str] | None
    table_footnote: list[str] | None
    page_idx: int


ContentItem = TextItem | FurnitureItem | ImageItem | TableItem


@dataclass(frozen=True)
class ParseResult:
    content_list: list[ContentItem]
    pages: list[int]
    """Halaman yang dibaca parse ini. Halaman lain memakai teks PDF pengganti itu sendiri;
    kosong berarti tidak ada yang perlu dibaca selain text layer-nya."""
    structure: list | None = None
    """Tree jadi (xlsx: satu node per sheet); ``None`` berarti PageIndex yang membangunnya."""
