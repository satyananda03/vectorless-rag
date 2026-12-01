"""One event loop for the parsers' coroutines, whichever document thread starts them.

``submit_document`` is synchronous, but its parsers are coroutines. They share objects bound to a single event
loop: the VLM's HTTP connection pool and the semaphores capping Office conversions and Textract jobs. With
``asyncio.run`` per document thread, documents indexed at the same time fail or hang on those objects.

A host running ``submit_document`` on worker threads wraps the call in :func:`host_loop`. A ``ContextVar``, like
:mod:`~vectorless_rag.storage.scope`: it reaches the thread only if the host carries its context there. Without a
host loop (scripts, one document at a time) each coroutine still gets its own ``asyncio.run``.
"""
import asyncio
from collections.abc import Coroutine
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

from pageindex.utils import run_off_loop

T = TypeVar("T")

_host_loop: ContextVar[asyncio.AbstractEventLoop | None] = ContextVar("vectorless_host_loop", default=None)


@contextmanager
def host_loop(loop: asyncio.AbstractEventLoop):
    """Inside this block, :func:`run_coroutine` runs on ``loop``; never call it from ``loop``'s own thread."""
    token = _host_loop.set(loop)
    try:
        yield
    finally:
        _host_loop.reset(token)


def run_coroutine(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion and block this thread until it ends; its exceptions are raised here."""
    loop = _host_loop.get()
    if loop is None:
        return run_off_loop(asyncio.run, coro)
    # The task inherits this thread's context, so progress and the document's ContextVars follow it.
    return asyncio.run_coroutine_threadsafe(coro, loop).result()
