"""Database connection management.

Each character gets its own SQLite file under the data directory.
"""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import structlog

log = structlog.get_logger()

_connections: dict[str, aiosqlite.Connection] = {}


async def get_connection(data_dir: str, character_slug: str) -> aiosqlite.Connection:
    """Get or create an async SQLite connection for a character."""
    key = f"{data_dir}/{character_slug}"
    if key not in _connections:
        db_path = Path(data_dir) / f"{character_slug}.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(db_path))
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA foreign_keys=ON")
        _connections[key] = conn
        log.info("db_connected", path=str(db_path))
    return _connections[key]


async def close_all():
    """Close all open database connections."""
    for key, conn in _connections.items():
        await conn.close()
        log.debug("db_closed", key=key)
    _connections.clear()
