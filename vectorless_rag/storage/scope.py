"""What one read-tool call can return, so a store fetches only that instead of whole workspaces and documents.

The read tools already restrict every lookup to their ``doc_ids``, and ``get_page_content`` keeps only the
pages it was asked for, so a store that honours the scope returns exactly what the tool would have kept. A
store that ignores it (the file store) stays correct, only slower. Set by :func:`vectorless_rag.pageindex_tools`
around each call; read by :class:`vectorless_rag.storage.postgres.PgDocStore`. A ``ContextVar``, so it follows
the call into ``asyncio.to_thread`` and never leaks to another call.
"""
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class ReadScope:
    #: Documents the call may see; ``None`` = every document of the workspace.
    doc_ids: frozenset[str] | None = None
    #: Pages ``get_page_content`` asked for; ``None`` = every page.
    pages: frozenset[int] | None = None


_scope: ContextVar[ReadScope] = ContextVar("vectorless_read_scope", default=ReadScope())


def current() -> ReadScope:
    return _scope.get()


@contextmanager
def scoped(doc_ids: Iterable[str] | None = None, pages: Iterable[int] | None = None):
    token = _scope.set(ReadScope(None if doc_ids is None else frozenset(doc_ids),
                                 None if pages is None else frozenset(pages)))
    try:
        yield
    finally:
        _scope.reset(token)
