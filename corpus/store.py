"""DuckDB storage. Raw usernames live only in this database (under _private/)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb
import pyarrow as pa

ITEM_COLUMNS = [
    ("kind", pa.string()),        # 'post' | 'comment'
    ("id", pa.string()),
    ("author", pa.string()),
    ("subreddit", pa.string()),
    ("created_utc", pa.int64()),
    ("title", pa.string()),
    ("body", pa.string()),        # selftext for posts, body for comments
    ("score", pa.int64()),
    ("link_id", pa.string()),
    ("parent_id", pa.string()),
    ("source", pa.string()),      # seed:<backend> | history:<backend>
]
ITEM_SCHEMA = pa.schema(ITEM_COLUMNS)

DDL = """
CREATE TABLE IF NOT EXISTS items (
    kind VARCHAR, id VARCHAR, author VARCHAR, subreddit VARCHAR,
    created_utc BIGINT, title VARCHAR, body VARCHAR, score BIGINT,
    link_id VARCHAR, parent_id VARCHAR, source VARCHAR,
    PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS state (key VARCHAR PRIMARY KEY, value VARCHAR);
CREATE TABLE IF NOT EXISTS disclosures (
    kind VARCHAR, id VARCHAR, author VARCHAR, created_utc BIGINT, subreddit VARCHAR,
    category VARCHAR, grp VARCHAR, confidence VARCHAR, pattern VARCHAR,
    matched VARCHAR, sentence VARCHAR
);
CREATE TABLE IF NOT EXISTS third_party (
    kind VARCHAR, id VARCHAR, author VARCHAR, created_utc BIGINT, subreddit VARCHAR,
    category VARCHAR, sentence VARCHAR
);
CREATE TABLE IF NOT EXISTS streams (
    subreddit VARCHAR, seed_group VARCHAR, kind VARCHAR, start_ts BIGINT, end_ts BIGINT,
    archive_total BIGINT, windows_planned INTEGER
);
CREATE TABLE IF NOT EXISTS windows (
    subreddit VARCHAR, kind VARCHAR, phase INTEGER, year INTEGER, ts BIGINT,
    n_items INTEGER, first_ts BIGINT, last_ts BIGINT, density DOUBLE
);
CREATE TABLE IF NOT EXISTS volume_est (subreddit VARCHAR, kind VARCHAR, year INTEGER, est_items DOUBLE);
CREATE TABLE IF NOT EXISTS judgments (
    kind VARCHAR, id VARCHAR, score DOUBLE, onset DOUBLE, insight DOUBLE, phenomenology DOUBLE,
    articulacy DOUBLE, note VARCHAR, model VARCHAR, judged_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS post_meta (id VARCHAR PRIMARY KEY, num_comments INTEGER);
CREATE TABLE IF NOT EXISTS targets (
    author VARCHAR PRIMARY KEY, selected_at TIMESTAMP DEFAULT current_timestamp
);
"""


MIGRATIONS = [("stance", "VARCHAR"), ("stage", "VARCHAR"), ("screen_score", "DOUBLE"), ("topics", "VARCHAR"),
              ("prev_score", "DOUBLE"), ("prev_model", "VARCHAR"), ("raw_score", "DOUBLE"), ("severity", "DOUBLE")]   # v10: re-grades keep the old grade


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path))
        self.touched: list[tuple[str, str]] = []     # keys offered to insert_items since last read (v8 engine)
        self.con.execute(DDL)
        for col, typ in MIGRATIONS:      # databases saved by earlier versions (resume)
            self.con.execute(f"ALTER TABLE judgments ADD COLUMN IF NOT EXISTS {col} {typ}")

    def close(self) -> None:
        self.con.close()

    # ---- state -------------------------------------------------------
    def get_state(self, key: str, default: str | None = None) -> str | None:
        r = self.con.execute("SELECT value FROM state WHERE key = ?", [key]).fetchall()
        return r[0][0] if r else default

    def set_state(self, key: str, value: str) -> None:
        self.con.execute(
            "INSERT INTO state VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [key, str(value)],
        )

    # ---- items -------------------------------------------------------
    def insert_items(self, rows: Iterable[dict]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        self.touched.extend((r.get("kind"), r.get("id")) for r in rows)
        cols = {name: [r.get(name) for r in rows] for name, _ in ITEM_COLUMNS}
        table = pa.table(cols, schema=ITEM_SCHEMA)
        before = self.count_items()
        self.con.register("_batch", table)
        try:
            self.con.execute("INSERT OR IGNORE INTO items SELECT * FROM _batch")
        finally:
            self.con.unregister("_batch")
        return self.count_items() - before

    def insert_items_sql(self, select_sql: str, params: list | None = None) -> int:
        """INSERT OR IGNORE from a SELECT that yields the items columns in order."""
        before = self.count_items()
        self.con.execute(f"INSERT OR IGNORE INTO items {select_sql}", params or [])
        return self.count_items() - before

    def count_items(self) -> int:
        return self.con.execute("SELECT count(*) FROM items").fetchall()[0][0]
