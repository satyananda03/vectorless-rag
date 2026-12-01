from types import SimpleNamespace
from unittest import mock

from pageindex.errors import PageIndexAPIError
from pageindex.local_api import LocalAPI

from vectorless_rag.multimodal_api import MultimodalLocalAPI

REFUSED = PageIndexAPIError("Failed to submit document: PageIndex Flash found no layout structure")


def _api() -> MultimodalLocalAPI:
    api = object.__new__(MultimodalLocalAPI)
    api._init_multimodal()
    api._index_standard = mock.Mock(return_value=(["tree"], "description"))
    return api


def test_refused_flash_falls_back_to_standard_on_parsed_pages():
    api = _api()
    api._parsed["work.pdf"] = SimpleNamespace(markdown=["page 1", "page 2"])
    with mock.patch.object(LocalAPI, "_index_flash", side_effect=REFUSED):
        assert api._index_flash("work.pdf") == (["tree"], "description")
    api._index_standard.assert_called_once_with("work.pdf", ["page 1", "page 2"])  # no second Textract


def test_refused_flash_without_parse_uses_the_pdf_text():
    api = _api()
    with mock.patch.object(LocalAPI, "_index_flash", side_effect=REFUSED), \
         mock.patch.object(LocalAPI, "_extract_page_texts", return_value=["text"]):
        api._index_flash("work.pdf")
    api._index_standard.assert_called_once_with("work.pdf", ["text"])


def test_other_errors_are_not_swallowed():
    api = _api()
    with mock.patch.object(LocalAPI, "_index_flash", side_effect=RuntimeError("model down")):
        try:
            api._index_flash("work.pdf")
        except RuntimeError:
            pass
        else:
            raise AssertionError("RuntimeError must propagate")
    api._index_standard.assert_not_called()


if __name__ == "__main__":
    test_refused_flash_falls_back_to_standard_on_parsed_pages()
    test_refused_flash_without_parse_uses_the_pdf_text()
    test_other_errors_are_not_swallowed()
    print("ok")
