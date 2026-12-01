"""PageIndex's LocalAPI fed by ``parser``: any supported file → PDF → page texts.

PageIndex itself is unchanged and imported, not copied. Every submit runs through
upstream's ``LocalAPI.submit_document`` and ``page_index_flash``; this module plugs
into them at four points:

* ``submit_document``: a supported file becomes the PDF PageIndex indexes
  (``router.to_pdf``), under a ``<uuid>.pdf`` in a work dir.
* ``_extract_page_texts``: ``router.parse_file`` reads the file (Textract on the
  visual pages of a PDF, VLM per slide, the sheets of a workbook, ...). Its text
  (tables as markdown, figures described by the VLM from their S3 URL, headers and
  footers kept) replaces the text of the pages it read; every other page keeps its
  original PyPDF2 text. A PDF with a text layer falls back to that text when the
  parser, S3 or the VLM fails. Upstream calls it after validating the submit's
  arguments, so a refused submit is never billed.
* ``extract_toc`` (patched in ``pageindex.flash.api`` by ``install``): Flash's own
  tree, with the parser's text in ``page_texts`` on the pages it read, so summaries
  and expand see the tables and figure descriptions. A PDF Flash cannot read (no
  text layer, no bookmarks) gets its tree from the parser's headings. Either way a
  ``BAB <n>`` chapter is always top-level (``hoist_chapters`` /
  ``normalize_chapters``).
* ``_index_flash``: a document Flash refuses (no structure found) is indexed in
  standard mode from the same page texts instead of failing the submit.

Every submit is stored under the submitted file's own name (``_unique_doc_name``).
"""
import copy
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from pageindex.errors import PageIndexAPIError
from pageindex.local_api import LocalAPI
from pageindex.naming import sanitize_filename
from pageindex.utils import run_off_loop

from . import progress
from .host_loop import run_coroutine
from .config import settings

logger = logging.getLogger(__name__)

HEADING_MIN_CHARS, HEADING_MAX_CHARS = 3, 200
# In government documents "BAB <n>" is always a top-level chapter, whatever its font.
CHAPTER_HEADING = re.compile(r"^BAB\s+[IVXLC\d]+\b", re.I)
CHAPTER_LABEL = re.compile(r"^BAB\s+[IVXLC\d]+\.?$", re.I)  # "BAB I" without its title (split by a parser)
# Set to a directory to keep the parser's work files (Textract JSON, figure crops, slides).
DEBUG_DIR_ENV = "PAGEINDEX_MM_DEBUG_DIR"
# A figure's VLM description in the page text, closed so code can find where it ends.
FIGURE_BLOCK = re.compile(r"<gambar\b[^>]*>.*?</gambar>", re.S)


@dataclass
class Parsed:
    content_list: list
    markdown: list   # one string per page -> pages.json
    plain: list      # one string per page -> Flash's page_texts (no '#', no header/footer)
    visual_pages: list = field(default_factory=list)  # 0-based pages the parser read
    structure: list | None = None  # the parser's own tree (a spreadsheet: one node per sheet)


# The Parsed of the document being indexed. Set by MultimodalLocalAPI._index_flash on
# the thread that then runs page_index_flash, read by the extract_toc hook.
_CURRENT: ContextVar[Parsed | None] = ContextVar("pageindex_mm_parsed", default=None)


# ── pure helpers ──

def has_text_layer(pdf_path) -> bool:
    import pymupdf
    with pymupdf.open(pdf_path) as doc:
        return any(page.get_text().strip() for page in doc)


def merge_pages(parsed: list[str], original: list[str], pages: list[int]) -> list[str]:
    """The parser's text on the pages it read, the original text everywhere else."""
    chosen = set(pages)
    return [parsed[i] if i in chosen else original[i] for i in range(len(original))]


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _item_block(item: dict, recent_text: str = "") -> tuple[str, str] | None:
    """(markdown, plain) of one content-list item, or None when it carries nothing.

    A table caption already written by the text just above it (Textract often reports
    the same line as both a layout text and the table title) is not repeated.
    """
    kind = item.get("type")
    if kind == "text":
        text = (item.get("text") or "").strip()
        if not text:
            return None
        level = item.get("text_level")
        return (f"{'#' * level} {text}" if level else text), text
    if kind == "table":
        captions = [c for c in item.get("table_caption") or [] if _norm(c) not in recent_text]
        parts = [*captions, item.get("table_body") or "",
                 *(item.get("table_footnote") or [])]
        block = "\n\n".join(p.strip() for p in parts if p and p.strip())
        return (block, block) if block else None
    if kind == "image":
        block = f'<gambar src="{item.get("img_path", "")}">\n{(item.get("img_description") or "").strip()}\n</gambar>'
        return block, block
    return None


def page_snippet(text: str, n_chars: int) -> str:
    """The first ``n_chars`` of a page with its figure descriptions moved to the end.

    A letterhead emblem's description would otherwise fill the snippet before the title
    under it; a page that is only figures still gets a snippet.
    """
    return "\n".join([FIGURE_BLOCK.sub("", text).strip(), *FIGURE_BLOCK.findall(text)])[:n_chars]


def render_pages(content_list: list, n_pages: int) -> tuple[list, list]:
    """One markdown and one plain string per page, ``""`` for a page with nothing.

    Markdown opens with the page's ``header`` items and ends with its ``footer`` items;
    plain (summaries) carries neither.
    """
    headers = [[] for _ in range(n_pages)]
    footers = [[] for _ in range(n_pages)]
    md = [[] for _ in range(n_pages)]
    plain = [[] for _ in range(n_pages)]
    recent = [[] for _ in range(n_pages)]   # the last text blocks of each page
    for item in content_list:
        page = item.get("page_idx")
        if not isinstance(page, int) or not 0 <= page < n_pages:
            continue
        if item.get("type") in ("header", "footer"):
            if text := (item.get("text") or "").strip():
                (headers if item["type"] == "header" else footers)[page].append(text)
            continue
        block = _item_block(item, _norm(" ".join(recent[page][-3:])))
        if block is None:
            continue
        md[page].append(block[0])
        plain[page].append(block[1])
        recent[page] = recent[page] + [block[1]] if item.get("type") == "text" else []
    markdown = ["\n\n".join(headers[p] + md[p] + footers[p]) for p in range(n_pages)]
    return markdown, ["\n".join(p) for p in plain]


def heading_items(content_list: list) -> list:
    """Parser headings as the flat items ``utils.post_processing`` turns into a tree.

    TITLE (level 1) is a top-level node, SECTION_HEADER (level 2) sits under the
    latest TITLE (top-level before the first one). A heading repeated on two or
    more pages is a letterhead and is dropped.
    """
    first_on_page = {}
    for index, item in enumerate(content_list):
        if _item_block(item) is not None:
            first_on_page.setdefault(item.get("page_idx"), index)

    candidates = [
        (index, item) for index, item in enumerate(content_list)
        if item.get("type") == "text" and item.get("text_level") in (1, 2)
        and HEADING_MIN_CHARS <= len((item.get("text") or "").strip()) <= HEADING_MAX_CHARS
    ]
    pages_of = {}
    for _, item in candidates:
        pages_of.setdefault(item["text"].strip().casefold(), set()).add(item.get("page_idx"))

    items, top, sub, under_title = [], 0, 0, False
    for index, item in candidates:
        title = item["text"].strip()
        if len(pages_of[title.casefold()]) > 1:
            continue
        if item["text_level"] == 1 or not under_title:
            top, sub = top + 1, 0
            under_title = under_title or item["text_level"] == 1
            code = str(top)
        else:
            sub += 1
            code = f"{top}.{sub}"
        items.append({
            "structure": code,
            "title": title,
            "physical_index": item["page_idx"] + 1,
            "appear_start": "yes" if first_on_page.get(item["page_idx"]) == index else "no",
        })
    return items


def normalize_chapters(content_list: list) -> list:
    """Parser headings with chapters made consistent; a copy, ``content_list`` is unchanged.

    Textract and LlamaParse level a heading by its look, so ``BAB II`` can be level 1 while
    ``BAB III`` is level 2, and LlamaParse splits ``BAB I`` from its title. A chapter label
    is joined to the heading after it on the same page; in a document with chapters, a
    chapter is level 1 and every other heading level 2. Other documents keep the parser's levels.
    """
    items = []
    for item in content_list:
        prev = items[-1] if items else None
        if ("text_level" in item and prev and "text_level" in prev and prev["page_idx"] == item["page_idx"]
                and CHAPTER_LABEL.match(prev["text"].strip())):
            items[-1] = {**prev, "text": f"{prev['text'].strip()} {item['text'].strip()}"}
        else:
            items.append(item)
    is_chapter = lambda item: "text_level" in item and CHAPTER_HEADING.match(item["text"].strip())
    if not any(map(is_chapter, items)):
        return items
    return [{**item, "text_level": 1 if is_chapter(item) else 2} if "text_level" in item else item
            for item in items]


def build_structure(content_list: list, n_pages: int) -> list:
    """Tree ``{title, start_index, end_index, nodes}`` from the parser's headings."""
    from pageindex.utils import cover_subtree_ranges, post_processing
    items = heading_items(normalize_chapters(content_list))
    if not items:
        return []
    return cover_subtree_ranges(post_processing(items, n_pages))


def hoist_chapters(nodes: list) -> list:
    """Flash's tree with every nested chapter (and its subtree) moved up beside its top-level ancestor.

    Flash has no style cue when chapter headings share the body font, so it nests a chapter
    under the one before it, e.g. a LAMPIRAN restarting at ``BAB I`` under ``BAB IV``.
    """
    top = []
    for node in nodes:
        lifted = _pop_chapters(node)
        top.append(node)
        top.extend(hoist_chapters(lifted))
    return top


def _pop_chapters(node: dict) -> list:
    """Remove the chapters nested in ``node``'s subtree, in reading order; ``node`` then ends where the first begins."""
    lifted, kept = [], []
    for child in node.get("nodes") or []:
        if CHAPTER_HEADING.match(child["title"].strip()):
            lifted.append(child)
        else:
            lifted += _pop_chapters(child)
            kept.append(child)
    node["nodes"] = kept
    if lifted:
        node["end_index"] = max(node["start_index"], min(node["end_index"], lifted[0]["start_index"]))
    return lifted


# ── the extract_toc hook ──

_original_extract_toc = None


def _extract_toc(doc_handle, *args, **kwargs):
    """``pageindex.flash.main.extract_toc`` with nested chapters hoisted (``hoist_chapters``),
    and the parse of the document being indexed (``_CURRENT``) folded in."""
    parsed = _CURRENT.get()
    if parsed is not None and parsed.structure is not None:
        # the parser's own tree (a spreadsheet: its PDF is blank, the sheets are the tree)
        return {"doc_name": Path(str(doc_handle)).name, "doc_title": None,
                "structure": copy.deepcopy(parsed.structure),
                "has_abstract_or_references_section": False,
                "page_texts": list(parsed.plain), "toc_source": "parser"}
    result = _original_extract_toc(doc_handle, *args, **kwargs)
    result["structure"] = hoist_chapters(result.get("structure") or [])
    if parsed is None:
        return result
    texts = result.get("page_texts")
    if not texts:
        # bookmark-only extraction: no page text at all
        result["page_texts"] = list(parsed.plain)
    elif len(texts) == len(parsed.plain):
        # pdfium's text stays on the other pages: Flash's titles were matched against it
        for page in parsed.visual_pages:
            texts[page] = parsed.plain[page]
    else:
        logger.warning(f"[multimodal] {result.get('doc_name')}: Flash sees {len(texts)} pages, "
                       f"the parser {len(parsed.plain)}; summaries use Flash's text")
    if not result.get("structure"):
        # no text layer and no bookmarks; empty here, Flash falls back to a node per page
        result["structure"] = build_structure(parsed.content_list, len(parsed.plain))
    return result


_extract_toc.multimodal = True


def install() -> None:
    """Route Flash's extraction through ``_extract_toc`` and set its flat-tree limit; idempotent."""
    global _original_extract_toc
    import pageindex.flash.api as flash_api
    flash_api.FLAT_TREE_MAX_NODES = settings.flat_tree_max_nodes
    if getattr(flash_api.extract_toc, "multimodal", False):
        return
    _original_extract_toc = flash_api.extract_toc
    flash_api.extract_toc = _extract_toc


# ── the API ──

class MultimodalLocalAPI(LocalAPI):
    """Made by ``MultimodalClient`` swapping the class of its ``LocalAPI``, so the
    constructor stays upstream's; ``_init_multimodal`` adds this class's state."""

    def _init_multimodal(self) -> None:
        self._lock = threading.Lock()
        # keyed by the work-dir PDF a submit indexes (str path, name for _display_names)
        self._sources: dict[str, Path] = {}      # -> the submitted file
        self._parsed: dict[str, Parsed] = {}     # -> its Textract / spreadsheet parse
        self._display_names: dict[str, str] = {}  # -> the submitted file's name

    def submit_document(self, file_path: str, mode: str | None = None, **kwargs):
        from .parser import router
        src = Path(os.path.abspath(os.path.expanduser(str(file_path))))
        if not src.is_file() or router.parser_for(src) is None:
            # upstream's own error: no such file, or not a PDF
            return super().submit_document(file_path, mode=mode, **kwargs)
        # Stage ids follow hybrid_rag's ingest (parse → multimodal → chunk), so the frontend reads one vocabulary.
        progress.stage("parse")
        tmp = Path(tempfile.mkdtemp(prefix="pageindex_mm_"))
        # a fresh name per submit: two submits of one file never share a work PDF
        pdf = tmp / f"{uuid.uuid4().hex}.pdf"
        try:
            try:
                run_coroutine(router.to_pdf(src, pdf))
            except Exception as e:
                raise PageIndexAPIError(
                    f"Failed to submit document: could not convert {src.name} to PDF: {e}") from e
            with self._lock:
                self._sources[str(pdf)] = src
                self._display_names[pdf.name] = sanitize_filename(src.name)
            return super().submit_document(str(pdf), mode=mode, **kwargs)
        finally:
            with self._lock:
                self._sources.pop(str(pdf), None)
                self._parsed.pop(str(pdf), None)
                self._display_names.pop(pdf.name, None)
            _discard_workdir(tmp, src.stem)

    def _unique_doc_name(self, name: str) -> str:
        with self._lock:
            name = self._display_names.get(name, name)
        return super()._unique_doc_name(name)

    def _extract_page_texts(self, file_path: str) -> list[str]:
        with self._lock:
            src = self._sources.get(file_path)
        if src is None:
            return LocalAPI._extract_page_texts(file_path)
        pdf = Path(file_path)
        parsed = run_off_loop(self._parse, src, pdf, pdf.parent)
        if parsed is None:
            return LocalAPI._extract_page_texts(file_path)
        with self._lock:
            self._parsed[file_path] = parsed
        return list(parsed.markdown)

    def _index_flash(self, file_path: str):
        # runs on the thread page_index_flash (and so the hook) runs on
        progress.stage("chunk")  # the page tree (sections + summaries) is how this index splits a document
        with self._lock:
            parsed = self._parsed.get(file_path)
        token = _CURRENT.set(parsed)
        try:
            return super()._index_flash(file_path)
        except PageIndexAPIError as e:
            # Flash refuses a document it finds no structure in (no headings, a flat tree of more
            # than FLAT_TREE_MAX_NODES pages, no text layer). Standard builds the tree with the model
            # from the same page texts, so the parser is not run again. The store still records
            # mode "flash": upstream writes the mode the submit was called with.
            logger.warning(f"Flash refused {file_path}, indexing in standard mode: {e}")
            pages = list(parsed.markdown) if parsed else LocalAPI._extract_page_texts(file_path)
            return self._index_standard(file_path, pages)
        finally:
            _CURRENT.reset(token)

    def _parse(self, src: Path, pdf: Path, tmp: Path) -> Parsed | None:
        """``router.parse_file`` → page texts; None keeps the PDF's own (PyPDF2) text.

        Pages the parser read get its text; every other page keeps the original text,
        byte for byte. A failure falls back to that text when the PDF has a text layer,
        and fails the submit when it has none (a scan, an image, a spreadsheet, a json).
        """
        import pymupdf
        from .parser import router
        try:
            original = LocalAPI._extract_page_texts(str(pdf))
        except Exception:
            return None   # the original path reports an unreadable PDF its own way
        with pymupdf.open(pdf) as doc:
            n_pages = doc.page_count
        if len(original) != n_pages:
            logger.warning(f"[multimodal] {pdf.name}: PyPDF2 sees {len(original)} pages, "
                           f"PyMuPDF {n_pages}; pakai teks asli (PyPDF2)")
            return None
        try:
            result = run_coroutine(router.parse_file(src, pdf, tmp, sanitize_filename(src.stem)))
        except Exception as e:
            if has_text_layer(pdf):
                logger.warning(f"[multimodal] {src.name}: parser/S3/VLM gagal, "
                               f"pakai teks asli (PyPDF2): {e}", exc_info=True)
                return None
            raise PageIndexAPIError(f"Failed to submit document: could not parse {src.name}: {e}") from e
        if not result.pages:
            return None
        markdown, plain = render_pages(result.content_list, n_pages)
        return Parsed(result.content_list, merge_pages(markdown, original, result.pages),
                      merge_pages(plain, original, result.pages),
                      visual_pages=list(result.pages), structure=result.structure)


# ── submit helpers ──

def _discard_workdir(tmp: Path, stem: str) -> None:
    """Remove a submit's work dir, keeping a copy under ``PAGEINDEX_MM_DEBUG_DIR`` when set."""
    debug_dir = os.environ.get(DEBUG_DIR_ENV)
    if debug_dir:
        shutil.copytree(tmp, Path(debug_dir) / stem, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
