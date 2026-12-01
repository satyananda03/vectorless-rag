""":class:`DocStore` with a Redis read-through cache of each document.

A document never changes once saved (``LocalAPI`` saves it once; a re-index is a new document), so its rows
are safe to cache. One Redis hash per document, ``{prefix}:{workspace}:{doc_id}``, in two field groups written
in one transaction each, so a group is whole or absent:

* ``meta`` + ``tree`` — on the first metadata or tree read;
* ``idx`` (page numbers) + ``p:{n}`` (page markdown) — on the first page read, all pages at once.

Reads then take only the fields they need (``HMGET``), so a tool call that asks for page 3 moves page 3,
whether it comes from Redis or, scoped, from Postgres. The key expires after ``ttl`` seconds and is deleted
when the document is saved or deleted. The document list is not cached (it changes with every upload);
scoped to a tool's documents it is built from their cached metadata.

Redis is only an accelerator: any Redis error falls back to Postgres, so the cache can make reads faster but
never makes them fail. After an error Redis is skipped for :data:`RETRY_AFTER_S` seconds (a circuit breaker),
so a Redis that is down costs one timeout, not one per read.

Connection and TTL come from ``REDIS_*`` in :mod:`vectorless_rag.config`.
"""
import json
import logging
import time
from functools import lru_cache

from redis import Redis, RedisError

from vectorless_rag.config import settings
from vectorless_rag.storage.postgres import DocStore, requested_pages
from vectorless_rag.storage.scope import current

logger = logging.getLogger(__name__)

RETRY_AFTER_S = 30.0
_skip_until = 0.0  # one Redis for every store in the process, so one breaker


def _redis(op: str, call):
    """Run ``call()`` against Redis; ``None`` while the breaker is open or when it fails (and opens it)."""
    global _skip_until
    if time.monotonic() < _skip_until:
        return None
    try:
        return call()
    except RedisError as exc:
        _skip_until = time.monotonic() + RETRY_AFTER_S
        logger.warning("vectorless cache %s failed, Postgres only for %.0fs: %s", op, RETRY_AFTER_S, exc)
        return None


@lru_cache(maxsize=1)
def get_redis() -> Redis:
    """The process-wide Redis client, built on first use."""
    return Redis(host=settings.redis_host, port=settings.redis_port, password=settings.redis_password,
                 db=settings.redis_db, decode_responses=True)


class CachedDocStore(DocStore):
    """Document store for one workspace: Postgres as the source of truth, Redis in front of it."""

    def __init__(self, workspace: str):
        super().__init__(workspace)
        self._redis = get_redis()
        self._ttl = settings.redis_cache_ttl
        self._prefix = f"vl:{workspace}"

    def _key(self, doc_id: str) -> str:
        return f"{self._prefix}:{doc_id}"

    def _cached(self, doc_id: str, *fields: str) -> list | None:
        """``HMGET`` of ``fields``; ``None`` when Redis is unavailable."""
        return _redis("read", lambda: self._redis.hmget(self._key(doc_id), fields))

    def _fill(self, doc_id: str, fields: dict[str, str]) -> None:
        key = self._key(doc_id)
        _redis("write", lambda: self._redis.pipeline().hset(key, mapping=fields).expire(key, self._ttl).execute())

    def _evict(self, doc_id: str) -> None:
        # Missed while Redis is down: the TTL bounds a stale entry, and a deleted document is no longer reachable.
        _redis("evict", lambda: self._redis.delete(self._key(doc_id)))

    def _doc_field(self, doc_id: str, field: str):
        cached = self._cached(doc_id, field)
        if cached and cached[0] is not None:
            return json.loads(cached[0])
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT meta, tree FROM {self._docs} WHERE workspace = %s AND id = %s",
                               (self._workspace, doc_id)).fetchone()
        if row is None:
            return None
        if cached is not None:
            self._fill(doc_id, {"meta": json.dumps(row[0], ensure_ascii=False), "tree": json.dumps(row[1], ensure_ascii=False)})
        return row[0] if field == "meta" else row[1]

    def get_meta(self, doc_id: str) -> dict | None:
        return self._doc_field(doc_id, "meta")

    def get_tree(self, doc_id: str) -> list | None:
        return self._doc_field(doc_id, "tree")

    def get_pages(self, doc_id: str) -> list | None:
        wanted = current().pages
        numbers = sorted(wanted or ())
        cached = self._cached(doc_id, "idx", *(f"p:{n}" for n in numbers))
        if cached is None:
            return super().get_pages(doc_id)
        if cached[0] is None:  # first page read of this document: cache all of it
            pages = self.all_pages(doc_id)
            if not pages:
                return pages
            self._fill(doc_id, {"idx": json.dumps([p["page_index"] for p in pages]),
                                **{f"p:{p['page_index']}": p["markdown"] for p in pages}})
            if wanted is None:
                return pages
            return requested_pages({p["page_index"]: p["markdown"] for p in pages if p["page_index"] in wanted},
                                   pages[-1]["page_index"])
        index = json.loads(cached[0])
        if wanted is not None:
            return requested_pages({n: t for n, t in zip(numbers, cached[1:]) if t is not None}, index[-1])
        texts = self._cached(doc_id, *(f"p:{n}" for n in index))
        if texts is None:
            return self.all_pages(doc_id)
        return [{"page_index": n, "markdown": t} for n, t in zip(index, texts)]

    def list_metas(self) -> list[dict]:
        ids = current().doc_ids
        if ids is None:
            return super().list_metas()
        return [m for m in (self.get_meta(i) for i in sorted(ids)) if m is not None]

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        super().save_document(doc_id, meta, tree, pages)
        self._evict(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        deleted = super().delete_document(doc_id)
        self._evict(doc_id)
        return deleted
