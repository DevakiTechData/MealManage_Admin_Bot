from __future__ import annotations

import os
from functools import lru_cache

from storage.base import Storage
from storage.csv_storage import CsvStorage


@lru_cache(maxsize=1)
def get_storage(*, data_dir: str) -> Storage:
    """
    Storage backend selector.

    Env:
      - STORAGE_BACKEND=csv|db (default: csv)
      - DATABASE_URL=... (only used when STORAGE_BACKEND=db)
    """
    backend = (os.getenv("STORAGE_BACKEND") or "csv").strip().lower()

    if backend == "db":
        # Lazy import so CSV mode doesn't require SQLAlchemy installed.
        from storage.db_storage import DbStorage, default_sqlite_url

        database_url = (os.getenv("DATABASE_URL") or "").strip() or default_sqlite_url(data_dir)
        return DbStorage(database_url=database_url)

    return CsvStorage(data_dir=data_dir)

