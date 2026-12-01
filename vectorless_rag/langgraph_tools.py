"""PageIndex's read tools as LangGraph tools, for agents such as deepagents.

Each tool's description and argument schema are read from PageIndex at runtime
(``agent_tools._local_description`` / ``_local_schema``), so the model sees what
``client.chat``'s own agent sees, upstream changes included. Every call runs through
``agent_tools.call_tool``: validation, the JSON envelope, ``next_steps``, the
``doc_ids`` allowlist and the page ``citation`` are the SDK's own retrieval logic.

Each call runs inside a :mod:`~vectorless_rag.storage.scope` (its ``doc_ids`` and requested pages), so a store
that supports it reads one document and the asked pages instead of the whole workspace and document.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool
from pageindex.agent_tools import _local_description, _local_schema, _parse_page_spec, call_tool, tool_names

from vectorless_rag.storage.scope import scoped


def _requested_pages(name: str, arguments: dict) -> list[int] | None:
    """Pages a ``get_page_content`` call asks for, parsed by the SDK's own parser; ``None`` = not narrowed."""
    pages = arguments.get("pages")
    if name != "get_page_content" or not isinstance(pages, str):
        return None
    requested, _ = _parse_page_spec(pages, "")
    return requested


def pageindex_tools(client, doc_ids=None) -> list[BaseTool]:
    """The read tools bound to one client, scoped to ``doc_ids`` when given."""
    ids = [doc_ids] if isinstance(doc_ids, str) else doc_ids

    def make(name: str) -> BaseTool:
        def run(**arguments) -> str:
            with scoped(ids, _requested_pages(name, arguments)):
                envelope, _ = call_tool(client, name, arguments, doc_ids=doc_ids)
            return envelope

        return StructuredTool.from_function(run, name=name, description=_local_description(name),
                                            args_schema=_local_schema(name))

    return [make(name) for name in tool_names()]
