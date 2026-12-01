"""PostgreSQL for PageIndex: the document store and its tables."""

from .doc_store import PgDocStore, create_tables, requested_pages

__all__ = ["PgDocStore", "create_tables", "requested_pages"]
