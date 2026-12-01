from vectorless_rag.multimodal_api import _item_block, page_snippet

GARUDA = {"type": "image", "img_path": "https://s3/figure_p1.jpg",
          "img_description": "**Lambang Negara Republik Indonesia (Garuda Pancasila)**\n\n# Pita: BHINNEKA TUNGGAL IKA\n\n" + "x" * 400}


def test_title_under_letterhead_emblem_is_in_snippet():
    figure, _ = _item_block(GARUDA)
    page = f"{figure}\n\n# GUBERNUR JAWA TIMUR\n\nPERATURAN GUBERNUR JAWA TIMUR NOMOR 22 TAHUN 2025"
    snippet = page_snippet(page, 400)
    assert snippet.startswith("# GUBERNUR JAWA TIMUR\n\nPERATURAN GUBERNUR")
    assert "Garuda" in snippet  # the description is kept, after the text


def test_page_with_only_a_figure_still_has_a_snippet():
    figure, _ = _item_block(GARUDA)
    assert page_snippet(figure, 400).lstrip().startswith('<gambar src="https://s3/figure_p1.jpg">')


if __name__ == "__main__":
    test_title_under_letterhead_emblem_is_in_snippet()
    test_page_with_only_a_figure_still_has_a_snippet()
    print("ok")
