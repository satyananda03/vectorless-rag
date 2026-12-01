"""Read scope: the store returns only what ``get_page_content`` keeps, and the SDK still sees the page count."""
from vectorless_rag.langgraph_tools import _requested_pages
from vectorless_rag.storage.postgres import requested_pages
from vectorless_rag.storage.scope import current, scoped


def test_requested_pages_keeps_last_page_number():
    assert requested_pages({3: "c"}, 21) == [{"page_index": 3, "markdown": "c"}, {"page_index": 21, "markdown": ""}]
    assert requested_pages({21: "u"}, 21) == [{"page_index": 21, "markdown": "u"}]  # last page asked: real text
    assert requested_pages({}, None) is None  # document without pages


def test_tool_arguments_parsed_like_the_sdk():
    assert _requested_pages("get_page_content", {"pages": "1,3-4"}) == [1, 3, 4]
    assert _requested_pages("get_page_content", {"pages": "abc"}) is None  # SDK answers the error itself
    assert _requested_pages("get_document_structure", {"doc_name": "a"}) is None


def test_scope_is_per_call():
    with scoped(["d1"], [3]):
        assert current().doc_ids == {"d1"} and current().pages == {3}
    assert current().doc_ids is None and current().pages is None
