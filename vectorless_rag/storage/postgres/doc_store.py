"""PageIndex's document store in PostgreSQL instead of JSON files on disk.

``DocStore`` has the seven methods of ``pageindex.local_store.DocStore``, so it plugs into
``MultimodalClient(store=DocStore(workspace))`` and indexing, the read tools and delete work unchanged.
One store per workspace; a document's tree and pages are rows keyed by ``(workspace, id)``, and page
rows by page number, so two workspaces never see each other's documents or names.

Reads honour the :mod:`~vectorless_rag.storage.scope` of the current read-tool call: the document list is
narrowed to its ``doc_ids`` and page reads to the requested pages, both by primary key.

Connection and schema come from ``POSTGRES_*`` in :mod:`vectorless_rag.config`. The tables are created once
by ``python -m vectorless_rag.storage.postgres``, not at runtime.
"""
import atexit
import json
from contextlib import contextmanager
from functools import lru_cache
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from vectorless_rag.config import settings
from vectorless_rag.storage.scope import current

DDL = """
CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {schema}.vectorless_documents (
    workspace  TEXT NOT NULL,
    id         TEXT NOT NULL,
    name       TEXT NOT NULL,
    meta       JSONB NOT NULL,
    tree       JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace, id)
);
CREATE INDEX IF NOT EXISTS idx_vectorless_documents_name ON {schema}.vectorless_documents (workspace, name);
CREATE TABLE IF NOT EXISTS {schema}.vectorless_pages (
    workspace  TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    page_index INTEGER NOT NULL,
    markdown   TEXT NOT NULL,
    PRIMARY KEY (workspace, doc_id, page_index),
    FOREIGN KEY (workspace, doc_id) REFERENCES {schema}.vectorless_documents (workspace, id) ON DELETE CASCADE
);
"""

@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    """The process-wide connection pool, built on first use."""
    conninfo = make_conninfo(host=settings.postgres_host, port=settings.postgres_port,
                             dbname=settings.postgres_database, user=settings.postgres_user,
                             password=settings.postgres_password)
    pool = ConnectionPool(conninfo, open=True)
    atexit.register(pool.close)  # else its worker threads hold up interpreter exit
    return pool

def create_tables() -> None:
    """Idempotent DDL for the schema and its two tables."""
    with get_pool().connection() as conn:
        conn.execute(DDL.format(schema=settings.postgres_schema))

def _clean(text: str) -> str:
    """PostgreSQL rejects NUL and lone surrogates; the file store replaced them the same way."""
    return text.encode("utf-8", "replace").decode("utf-8").replace("\x00", "")

def _jsonb(value) -> Jsonb:
    return Jsonb(value, dumps=lambda v: _clean(json.dumps(v, ensure_ascii=False)).replace("\\u0000", ""))

def requested_pages(found: dict[int, str], last: int | None) -> list | None:
    """Requested pages plus the last page number with empty text: ``get_page_content`` takes the page count
    as the highest page it is given, and only ever shows the pages it asked for."""
    if last is None:
        return None
    return [{"page_index": n, "markdown": text} for n, text in sorted({last: "", **found}.items())]

class DocStore:
    """Document store for one workspace."""
    def __init__(self, workspace: str):
        self._pool = get_pool()
        self._workspace = workspace
        self._docs = f"{settings.postgres_schema}.vectorless_documents"
        self._pages = f"{settings.postgres_schema}.vectorless_pages"

    @contextmanager
    def lock(self):
        """Cross-process mutex for name uniquing before save, per workspace."""
        with self._pool.connection() as conn:
            conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (self._docs + self._workspace,))
            try:
                yield
            finally:
                conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (self._docs + self._workspace,))

    def save_document(self, doc_id: str, meta: dict, tree: list, pages: list) -> None:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {self._docs} (workspace, id, name, meta, tree) VALUES (%s, %s, %s, %s, %s) "
                f"ON CONFLICT (workspace, id) DO UPDATE SET name = EXCLUDED.name, meta = EXCLUDED.meta, tree = EXCLUDED.tree",
                (self._workspace, doc_id, _clean(meta["name"]), _jsonb(meta), _jsonb(tree)),
            )
            cur.execute(f"DELETE FROM {self._pages} WHERE workspace = %s AND doc_id = %s", (self._workspace, doc_id))
            with cur.copy(f"COPY {self._pages} (workspace, doc_id, page_index, markdown) FROM STDIN") as copy:
                for page in pages:
                    copy.write_row((self._workspace, doc_id, page["page_index"], _clean(page["markdown"])))

    def _one(self, column: str, doc_id: str):
        with self._pool.connection() as conn:
            row = conn.execute(f"SELECT {column} FROM {self._docs} WHERE workspace = %s AND id = %s",
                                (self._workspace, doc_id)).fetchone()
        return row[0] if row else None

    def get_meta(self, doc_id: str) -> dict | None:
        return self._one("meta", doc_id)

    def get_tree(self, doc_id: str) -> list | None:
        return self._one("tree", doc_id)

    def get_pages(self, doc_id: str) -> list | None:
        pages = current().pages
        return self.all_pages(doc_id) if pages is None else self._some_pages(doc_id, pages)

    def all_pages(self, doc_id: str) -> list | None:
        """Every page, whatever the scope."""
        with self._pool.connection() as conn:
            rows = conn.execute(f"SELECT page_index, markdown FROM {self._pages} WHERE workspace = %s AND doc_id = %s "
                                f"ORDER BY page_index", (self._workspace, doc_id)).fetchall()
        return [{"page_index": p, "markdown": m} for p, m in rows] or None

    def _some_pages(self, doc_id: str, pages: frozenset[int]) -> list | None:
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT page_index, markdown FROM {self._pages} WHERE workspace = %s AND doc_id = %s "
                f"AND page_index = ANY(%s) UNION ALL "
                f"SELECT max(page_index), NULL FROM {self._pages} WHERE workspace = %s AND doc_id = %s",
                (self._workspace, doc_id, list(pages), self._workspace, doc_id)).fetchall()
        return requested_pages({p: m for p, m in rows if m is not None}, next(p for p, m in rows if m is None))

    def list_metas(self) -> list[dict]:
        ids = current().doc_ids
        query, params = f"SELECT meta FROM {self._docs} WHERE workspace = %s", [self._workspace]
        if ids is not None:
            query, params = query + " AND id = ANY(%s)", params + [list(ids)]
        with self._pool.connection() as conn:
            return [m for (m,) in conn.execute(query + " ORDER BY id", params)]

    def delete_document(self, doc_id: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute(f"DELETE FROM {self._docs} WHERE workspace = %s AND id = %s RETURNING id",
                                (self._workspace, doc_id)).fetchone() is not None

    def ids_with_metadata(self, **metadata) -> list[str]:
        """Documents submitted with ``metadata`` containing these pairs (``submit_document(metadata=...)``)."""
        with self._pool.connection() as conn:
            return [i for (i,) in conn.execute(
                f"SELECT id FROM {self._docs} WHERE workspace = %s AND meta -> 'metadata' @> %s",
                (self._workspace, Jsonb(metadata)))]