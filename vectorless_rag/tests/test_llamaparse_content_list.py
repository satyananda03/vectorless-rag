"""LlamaParse items (trimmed from examples/data/evaluasi_pemdi.pdf) → the same content list Textract makes."""
from vectorless_rag.parser.pdf.llamaparse.content_list import reconstruct_content_list, text_coverage


def box(x, y, w, h, label=None):
    return {"x": x, "y": y, "w": w, "h": h, "label": label}


PAGE = {
    "page_number": 2, "page_width": 612.0, "page_height": 963.0, "success": True,
    "items": [
        {"type": "header", "md": "- 2 -", "bbox": [box(302, 38, 11, 11)], "items": [
            {"type": "list", "md": "* 2 -", "ordered": False, "bbox": [box(302, 38, 11, 11, "list")],
             "items": [{"type": "text", "md": "2 -", "value": "2 -", "bbox": [box(302, 38, 11, 11, "header")]}]}]},
        {"type": "text", "md": "logo: Garuda Pancasila", "value": "logo: Garuda Pancasila",
         "bbox": [box(257, 82, 96, 99, "image")]},  # small figure: dropped, like Textract
        {"type": "heading", "level": 1, "md": "# PERATURAN MENTERI", "value": "PERATURAN MENTERI",
         "bbox": [box(117, 215, 377, 25, "paragraph_title")]},
        {"type": "heading", "level": 3, "md": "### Indikator 1", "value": "Indikator 1",
         "bbox": [box(70, 260, 300, 12, "caption")]},
        {"type": "list", "md": "1. a\n2. b", "ordered": True, "bbox": [box(70, 280, 400, 30, "list")], "items": [
            {"type": "text", "md": "a", "value": "Undang-Undang Nomor 59;", "bbox": None},
            {"type": "list", "md": "b", "ordered": False, "bbox": None,
             "items": [{"type": "text", "md": "b", "value": "Peraturan Presiden;", "bbox": None}]}]},
        {"type": "table", "md": "", "csv": "", "html": "", "bbox": [box(70, 320, 470, 100, "table")],
         "rows": [["No", "Aspek"], ["1", "Tata | Kelola"], [None, 5.0]]},
        {"type": "footer", "md": "jdih.menpan.go.id", "bbox": [box(70, 905, 89, 9)], "items": [
            {"type": "text", "md": "jdih.menpan.go.id", "value": "jdih.menpan.go.id", "bbox": None}]},
    ],
}


def test_items_map_to_textract_content_list():
    assert reconstruct_content_list([PAGE], "unused.pdf", "unused") == [
        {"type": "header", "text": "2 -", "page_idx": 1},
        {"type": "text", "text": "PERATURAN MENTERI", "page_idx": 1, "text_level": 1},
        {"type": "text", "text": "Indikator 1", "page_idx": 1, "text_level": 2},
        {"type": "text", "text": "Undang-Undang Nomor 59; Peraturan Presiden;", "page_idx": 1},
        {"type": "table", "table_body": "| No | Aspek |\n|---|---|\n| 1 | Tata / Kelola |\n|  | 5.0 |",
         "table_caption": None, "table_footnote": None, "page_idx": 1},
        {"type": "footer", "text": "jdih.menpan.go.id", "page_idx": 1},
    ]


def test_text_coverage_skips_figures():
    figure_area = 96 * 99
    all_area = sum(b["w"] * b["h"] for item in PAGE["items"] for b in item["bbox"])
    assert abs(text_coverage(PAGE) - (all_area - figure_area) / (612.0 * 963.0)) < 1e-9


if __name__ == "__main__":
    test_items_map_to_textract_content_list()
    test_text_coverage_skips_figures()
    print("ok")
