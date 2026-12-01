"""Chapters (BAB <n>) stay top-level in both trees; shapes taken from examples/data/evaluasi_pemdi.pdf."""
from vectorless_rag.multimodal_api import build_structure, hoist_chapters, normalize_chapters


def node(title, start, end, *children):
    return {"title": title, "start_index": start, "end_index": end, "nodes": list(children)}


def outline(nodes, depth=0):
    return [line for n in nodes for line in [("  " * depth) + n["title"], *outline(n.get("nodes") or [], depth + 1)]]


def test_flash_tree_hoists_nested_chapters():
    flash = [  # what Flash returns for evaluasi_pemdi.pdf (body font headings, no bookmarks)
        node("BAB I KETENTUAN UMUM", 2, 6, node("BAB II PELAKSANAAN", 4, 6)),
        node("BAB IV KETENTUAN PENUTUP", 6, 10,
             node("BAB I PENDAHULUAN", 8, 10, node("A. Latar Belakang", 8, 8))),
        node("BAB II METODE DAN INDIKATOR", 10, 41, node("c) Aspek Data", 16, 39)),
    ]
    tree = hoist_chapters(flash)
    assert outline(tree) == [
        "BAB I KETENTUAN UMUM", "BAB II PELAKSANAAN", "BAB IV KETENTUAN PENUTUP",
        "BAB I PENDAHULUAN", "  A. Latar Belakang", "BAB II METODE DAN INDIKATOR", "  c) Aspek Data",
    ]
    assert [(n["start_index"], n["end_index"]) for n in tree[:4]] == [(2, 4), (4, 6), (6, 8), (8, 10)]


def heading(text, page, level):
    return {"type": "text", "text": text, "page_idx": page, "text_level": level}


def test_parser_headings_make_consistent_chapters():
    content = [  # LlamaParse: "BAB I" split from its title, levels by look, BAB I/II repeated in the LAMPIRAN
        heading("PERATURAN MENTERI", 0, 1),
        heading("BAB I", 1, 2), heading("KETENTUAN UMUM", 1, 2), heading("Pasal 1", 1, 2),
        heading("BAB II", 3, 1), heading("PELAKSANAAN", 3, 1), heading("Pasal 3", 3, 2),
        heading("BAB III", 5, 2), heading("KETENTUAN PERALIHAN", 5, 2),
        heading("BAB I", 7, 2), heading("PENDAHULUAN", 7, 2), heading("A. Latar Belakang", 7, 2),
        heading("BAB II", 9, 1), heading("METODE", 9, 2),
    ]
    assert outline(build_structure(content, 10)) == [
        "PERATURAN MENTERI",
        "BAB I KETENTUAN UMUM", "  Pasal 1",
        "BAB II PELAKSANAAN", "  Pasal 3",
        "BAB III KETENTUAN PERALIHAN",
        "BAB I PENDAHULUAN", "  A. Latar Belakang",
        "BAB II METODE",
    ]


def test_documents_without_chapters_keep_parser_levels():
    content = [heading("Laporan", 0, 1), heading("Bab ini menjelaskan", 0, 2), heading("Lampiran Data", 1, 1)]
    assert normalize_chapters(content) == content
