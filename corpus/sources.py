"""Data backends.

ArcticShiftAPI  — targeted pulls by subreddit or author (polite, resumable)
HFShards        — Hugging Face Parquet mirror of the Arctic Shift dumps (bulk, month by month)
LocalFiles      — per-subreddit/per-user .zst / .jsonl / .ndjson files you downloaded yourself
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Callable, Iterator

import requests

POST_FIELDS = "id,author,subreddit,created_utc,title,selftext,score,num_comments"
COMMENT_FIELDS = "id,author,subreddit,created_utc,body,score,link_id,parent_id"


def normalise(raw: dict, kind: str, source: str) -> dict | None:
    """Map an Arctic Shift / Pushshift object to an items row."""
    author = raw.get("author")
    if not author:
        return None
    try:
        created = int(float(raw.get("created_utc") or 0))
    except (TypeError, ValueError):
        return None
    if kind == "post":
        title, body = raw.get("title"), raw.get("selftext")
        link_id = parent_id = None
    else:
        title, body = None, raw.get("body")
        link_id, parent_id = raw.get("link_id"), raw.get("parent_id")
        if body in ("[removed]", "[deleted]", None, ""):
            return None
    score = raw.get("score")
    try:
        score = int(score) if score is not None else None
    except (TypeError, ValueError):
        score = None
    return {
        "kind": kind, "id": str(raw.get("id")), "author": author,
        "subreddit": raw.get("subreddit"), "created_utc": created,
        "title": title, "body": body, "score": score,
        "link_id": link_id, "parent_id": parent_id, "source": source,
    }


# ====================================================================== API
class ArcticShiftAPI:
    def __init__(self, base_url: str, delay: float = 1.0, timeout: float = 60,
                 page_limit: int = 100, max_retries: int = 8,
                 session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print):
        self.base = base_url.rstrip("/")
        self.delay, self.timeout, self.page_limit, self.max_retries = delay, timeout, page_limit, max_retries
        self.max_delay = max(4.0, delay)
        self.base_delay = delay
        self._ok_streak = 0
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "psychosis-corpus/0.1 (research; low-rate)")
        self.sleep, self.log = sleep, log
        self._last = 0.0
        self.last_limit = page_limit
        self.requests = 0

    def _throttle(self) -> None:
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.monotonic()

    def get(self, endpoint: str, params: dict, max_retries: int | None = None) -> dict | list:
        params = {k: v for k, v in params.items() if v is not None}
        backoff = 2.0
        retries = max_retries or self.max_retries
        for attempt in range(1, retries + 1):
            self._throttle()
            self.requests += 1
            try:
                r = self.session.get(f"{self.base}{endpoint}", params=params, timeout=self.timeout)
            except requests.RequestException as e:
                self.log(f"  network error ({e.__class__.__name__}); retry {attempt}/{self.max_retries} in {backoff:.0f}s")
                self.sleep(backoff); backoff = min(backoff * 2, 120); continue
            if r.status_code == 429:
                reset = r.headers.get("X-RateLimit-Reset")
                wait = float(reset) + 1 if reset and reset.replace(".", "", 1).isdigit() else backoff
                self.log(f"  rate-limited; waiting {wait:.0f}s")
                self.sleep(wait); backoff = min(backoff * 2, 120); continue
            if r.status_code >= 500:
                self.log(f"  server {r.status_code}; retry {attempt}/{self.max_retries} in {backoff:.0f}s")
                self.sleep(backoff); backoff = min(backoff * 2, 120); continue
            try:
                data = r.json()
            except ValueError:
                self.log(f"  non-JSON response ({r.status_code}); retry in {backoff:.0f}s")
                self.sleep(backoff); backoff = min(backoff * 2, 120); continue
            if isinstance(data, dict) and data.get("error"):
                err = str(data["error"])
                low = err.lower()
                if any(t in low for t in ("timed out", "timeout", "slow down", "too many", "overload", "busy")) \
                        and attempt < retries:
                    # the archive is under load: back off, and pace every later request a little slower
                    self.delay = min(self.max_delay, self.delay + 0.5)
                    self._ok_streak = 0
                    if "timed out" in low:
                        params["limit"] = max(25, int(params.get("limit", self.page_limit)) // 2)
                    wait = backoff * 2.5
                    self.log(f"  archive busy ({err[:40]}); waiting {wait:.0f}s, pacing now {self.delay:.1f}s/request")
                    self.sleep(wait); backoff = min(backoff * 2, 60); continue
                raise RuntimeError(f"API error for {endpoint}: {err}")
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} for {endpoint}: {r.text[:120]}")
            self.last_limit = int(params.get("limit", self.page_limit))
            # v8: once the archive has recovered, speed back up (v7 stayed at its slowest pace all run)
            self._ok_streak += 1
            if self._ok_streak >= 15 and self.delay > self.base_delay:
                self.delay = max(self.base_delay, self.delay - 0.5)
                self._ok_streak = 0
            return data
        raise RuntimeError(f"Gave up after {retries} attempts: {endpoint}")

    def paginate(self, kind: str, *, subreddit: str | None = None, author: str | None = None,
                 after: int, before: int, max_items: int | None = None,
                 deadline: float | None = None) -> Iterator[tuple[list[dict], int]]:
        """Yield (raw_items, cursor) pages in ascending time order. Persist `cursor` to resume
        (pass it back as `after`)."""
        endpoint = "/api/posts/search" if kind == "post" else "/api/comments/search"
        fields = POST_FIELDS if kind == "post" else COMMENT_FIELDS
        cursor, seen, total = after, set(), 0
        while cursor < before:
            if deadline is not None and time.monotonic() > deadline:
                return
            data = self.get(endpoint, {
                "subreddit": subreddit, "author": author,
                "after": max(0, cursor - 1), "before": before,   # -1: tolerate exclusive `after`
                "sort": "asc", "limit": self.page_limit, "fields": fields,
            })
            items = data.get("data", []) if isinstance(data, dict) else (data or [])
            if not items:
                return
            new = [it for it in items if it.get("id") not in seen]
            last_ts = max(int(float(it.get("created_utc") or 0)) for it in items)
            if not new:
                # a full page sharing one timestamp: step forward a second
                cursor = last_ts + 1 if last_ts >= cursor else cursor + 1
                continue
            # remember ids in the overlap window so the next (overlapping) page dedupes cleanly
            seen = {it.get("id") for it in items if int(float(it.get("created_utc") or 0)) >= last_ts - 1}
            total += len(new)
            cursor = max(cursor, last_ts)
            yield new, cursor
            if max_items and total >= max_items:
                return
            if len(items) < self.last_limit:
                return          # a short page at the limit we actually asked for = end of window

    def subreddit_info(self, name: str) -> dict | None:
        data = self.get("/api/subreddits/search", {"subreddit": name, "limit": 1})
        items = data.get("data", []) if isinstance(data, dict) else data
        return items[0] if items else None


# ====================================================================== Hugging Face
SHARD_RE = re.compile(r"^data/(comments|submissions)/(\d{4})/(\d{2})/(\d+)\.parquet$")


class HFShards:
    def __init__(self, repo_ids: list[str], work_dir: Path, local_snapshot_dir: Path | None = None,
                 keep_downloads: bool = False, log: Callable[[str], None] = print):
        self.repo_ids = repo_ids
        self.work_dir = Path(work_dir)
        self.local = Path(local_snapshot_dir) if local_snapshot_dir else None
        self.keep = keep_downloads
        self.log = log
        self.repo_id: str | None = None
        self._files: list[str] | None = None

    def _list_files(self) -> list[str]:
        if self._files is not None:
            return self._files
        if self.local:
            root = self.local
            self._files = sorted(p.relative_to(root).as_posix() for p in root.glob("data/*/*/*/*.parquet"))
            self.repo_id = f"local:{root}"
            return self._files
        from huggingface_hub import HfApi
        api = HfApi()
        last_err = None
        for rid in self.repo_ids:
            try:
                self._files = sorted(api.list_repo_files(rid, repo_type="dataset"))
                self.repo_id = rid
                self.log(f"  using Hugging Face dataset {rid}")
                return self._files
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.log(f"  couldn't list {rid}: {e.__class__.__name__}: {e}")
        raise RuntimeError(f"No usable Hugging Face repo among {self.repo_ids}: {last_err}")

    def shards(self, kind: str, start_ym: str, end_ym: str) -> list[str]:
        folder = "submissions" if kind == "post" else "comments"
        out = []
        for f in self._list_files():
            m = SHARD_RE.match(f)
            if m and m.group(1) == folder and start_ym <= f"{m.group(2)}-{m.group(3)}" <= end_ym:
                out.append(f)
        return out

    def fetch(self, path: str) -> Path:
        if self.local:
            return self.local / path
        from huggingface_hub import hf_hub_download
        dest = self.work_dir / "hf_tmp"
        dest.mkdir(parents=True, exist_ok=True)
        return Path(hf_hub_download(self.repo_id, path, repo_type="dataset", local_dir=str(dest)))

    def release(self, local_path: Path) -> None:
        if self.local or self.keep:
            return
        try:
            Path(local_path).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def select_sql(kind: str, parquet_path: Path, source: str) -> str:
        """SELECT yielding items columns (aliased, in table order) from one shard."""
        p = str(parquet_path).replace("\\", "/").replace("'", "''")
        if kind == "post":
            return (f"SELECT 'post' AS kind, CAST(id AS VARCHAR) AS id, author, subreddit, "
                    f"CAST(created_utc AS BIGINT) AS created_utc, title, selftext AS body, "
                    f"CAST(score AS BIGINT) AS score, NULL::VARCHAR AS link_id, NULL::VARCHAR AS parent_id, "
                    f"'{source}' AS source FROM read_parquet('{p}')")
        return (f"SELECT 'comment' AS kind, CAST(id AS VARCHAR) AS id, author, subreddit, "
                f"CAST(created_utc AS BIGINT) AS created_utc, NULL::VARCHAR AS title, body, "
                f"CAST(score AS BIGINT) AS score, link_id, parent_id, "
                f"'{source}' AS source FROM read_parquet('{p}')")


# ====================================================================== local files
def _open_text(path: Path) -> io.TextIOBase:
    if path.suffix == ".zst":
        import zstandard
        fh = open(path, "rb")
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _kind_from_name(name: str) -> str | None:
    n = name.lower()
    if "comment" in n:
        return "comment"
    if "submission" in n or "post" in n:
        return "post"
    return None


def iter_local_files(folder: Path) -> Iterator[tuple[Path, str | None]]:
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and (p.suffix in (".zst", ".jsonl", ".ndjson") or p.name.endswith(".json")):
            yield p, _kind_from_name(p.name)


def iter_local_records(path: Path, kind_hint: str | None) -> Iterator[tuple[str, dict]]:
    """Yield (kind, raw) from newline-delimited JSON (optionally zstd). A .json file holding one
    JSON array is also accepted."""
    with _open_text(path) as fh:
        first = fh.read(1)
        if first == "[":
            rest = first + fh.read()
            for raw in json.loads(rest):
                yield _infer_kind(raw, kind_hint), raw
            return
        line_iter = (first + ln if i == 0 else ln for i, ln in enumerate(fh))
        for ln in line_iter:
            ln = ln.strip()
            if not ln:
                continue
            try:
                raw = json.loads(ln)
            except json.JSONDecodeError:
                continue
            yield _infer_kind(raw, kind_hint), raw


def _infer_kind(raw: dict, hint: str | None) -> str:
    if "body" in raw and "title" not in raw:
        return "comment"
    if "title" in raw:
        return "post"
    return hint or "comment"
