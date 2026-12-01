"""Create the schema and tables: ``python -m vectorless_rag.storage.postgres``."""
from .doc_store import create_tables

create_tables()
