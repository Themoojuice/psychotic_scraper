"""Load config.yaml and resolve paths."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    raw: dict
    base: Path

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path).resolve()
        with open(p, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(raw=raw, base=p.parent)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str | None = None) -> Path | None:
        v = self.get(dotted, default)
        if v is None:
            return None
        p = Path(v)
        return p if p.is_absolute() else (self.base / p)

    # ---- convenience -------------------------------------------------
    @property
    def output_dir(self) -> Path:
        d = self.path("output_dir", "data")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def private_dir(self) -> Path:
        d = self.output_dir / "_private"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def export_dir(self) -> Path:
        d = self.output_dir / "exports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def db_path(self) -> Path:
        return self.private_dir / "corpus.duckdb"

    def seed_subs(self) -> dict[str, list[str]]:
        s = self.get("seed_subreddits", {}) or {}
        return {k: list(v or []) for k, v in s.items()}

    def all_seed_subs(self) -> list[str]:
        out: list[str] = []
        for v in self.seed_subs().values():
            out.extend(v)
        return out

    def date_bounds(self) -> tuple[int, int, str, str]:
        """Return (after_epoch, before_epoch, 'YYYY-MM', 'YYYY-MM') — before is exclusive."""
        start = str(self.get("date_range.start", "2005-06"))
        end = str(self.get("date_range.end", "2030-12"))
        sy, sm = (int(x) for x in start.split("-"))
        ey, em = (int(x) for x in end.split("-"))
        after = int(dt.datetime(sy, sm, 1, tzinfo=dt.timezone.utc).timestamp())
        ny, nm = (ey + 1, 1) if em == 12 else (ey, em + 1)
        before = int(dt.datetime(ny, nm, 1, tzinfo=dt.timezone.utc).timestamp())
        return after, before, f"{sy:04d}-{sm:02d}", f"{ey:04d}-{em:02d}"

    def is_excluded_author(self, author: str | None) -> bool:
        if not author:
            return True
        if author in set(self.get("exclude_authors", []) or []):
            return True
        return any(author.endswith(s) for s in (self.get("exclude_author_suffixes", []) or []))
