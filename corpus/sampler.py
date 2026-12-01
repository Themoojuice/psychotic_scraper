"""Volume-weighted time-window sampling of the seed subreddits — a fast, representative pilot.

Instead of crawling every post, each subreddit x kind ("stream") gets a number of windows
in proportion to its size in the archive. A window is one page (up to 100 items) read forward
from a random moment.

  phase 1  one probe window per year, which estimates that year's posting density
  phase 2  the remaining windows, spread across years in proportion to the estimated volume

Phase 2 makes the sample roughly self-weighting by volume. Phase 1 oversamples quiet years
slightly, by one window each. Streams are interleaved, so if time runs out every subreddit
still has coverage.
"""
from __future__ import annotations

import datetime as dt
import random
import time
from itertools import zip_longest

from .config import Config
from .sources import COMMENT_FIELDS, POST_FIELDS, ArcticShiftAPI, normalise
from .store import Store

UTC = dt.timezone.utc


def year_bounds(y: int) -> tuple[int, int]:
    return (int(dt.datetime(y, 1, 1, tzinfo=UTC).timestamp()),
            int(dt.datetime(y + 1, 1, 1, tzinfo=UTC).timestamp()))


def year_of(ts: int) -> int:
    return dt.datetime.fromtimestamp(ts, UTC).year


def allocate(weights: dict, total: int, floor: int = 0) -> dict:
    """Largest-remainder allocation of `total` integer slots, proportional to weights, with a floor."""
    keys = list(weights)
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    if total <= floor * len(keys):
        base = {k: total // len(keys) for k in keys}
        for k in keys[: total - sum(base.values())]:
            base[k] += 1
        return base
    out = {k: floor for k in keys}
    rem = total - floor * len(keys)
    wsum = sum(max(0.0, float(weights[k])) for k in keys)
    if wsum <= 0:
        raw = {k: rem / len(keys) for k in keys}
    else:
        raw = {k: rem * max(0.0, float(weights[k])) / wsum for k in keys}
    for k in keys:
        out[k] += int(raw[k])
    left = total - sum(out.values())
    for k in sorted(keys, key=lambda k: raw[k] - int(raw[k]), reverse=True)[:left]:
        out[k] += 1
    return out


class Sampler:
    def __init__(self, cfg: Config, store: Store, api: ArcticShiftAPI, *, total_windows: int = 480,
                 min_windows: int = 6, test_windows: int = 8, page: int = 100, seed: int = 42,
                 log=print, kinds: list[str] | None = None, tick=None, source: str = "seed:sample"):
        self.cfg, self.store, self.api, self.log = cfg, store, api, log
        self.total_windows, self.min_windows, self.test_windows = total_windows, min_windows, test_windows
        self.page = page
        self.rng = random.Random(seed)
        self.streams: list[dict] = []
        self.kinds_override, self.tick, self.source = kinds, tick, source

    # ------------------------------------------------------------ plan
    def plan(self) -> list[dict]:
        after, before, *_ = self.cfg.date_bounds()
        before = min(before, int(time.time()))
        streams = []
        for group, subs in self.cfg.seed_subs().items():
            for sub in subs:
                try:
                    info = self.api.subreddit_info(sub) or {}
                except Exception as e:  # noqa: BLE001
                    self.log(f"  r/{sub}: couldn't read subreddit info ({e}); using defaults")
                    info = {}
                if not info:
                    self.log(f"  r/{sub}: not found in the archive — skipped")
                    continue
                meta = info.get("_meta") or {}
                name = info.get("display_name") or sub
                for kind, n_key, e_key in (("post", "num_posts", "earliest_post"),
                                           ("comment", "num_comments", "earliest_comment")):
                    if kind not in self._kinds():
                        continue
                    start = max(after, int(meta.get(e_key) or info.get("created_utc") or after))
                    if start >= before:
                        continue
                    streams.append({"subreddit": name, "group": group, "kind": kind,
                                    "start": start, "end": before,
                                    "total": int(meta.get(n_key) or 0)})
        lab = {i: s["total"] or 1 for i, s in enumerate(streams) if s["group"] != "unlabelled_test"}
        alloc = allocate(lab, self.total_windows, self.min_windows)
        for i, s in enumerate(streams):
            s["alloc"] = alloc.get(i, self.test_windows)
        self.streams = streams
        con = self.store.con
        con.execute("DELETE FROM streams WHERE kind IN (SELECT unnest(?::VARCHAR[]))", [self._kinds()])
        for s in streams:
            con.execute("INSERT INTO streams VALUES (?,?,?,?,?,?,?)",
                        [s["subreddit"], s["group"], s["kind"], s["start"], s["end"], s["total"], s["alloc"]])
        tot = sum(s["alloc"] for s in streams)
        self.log(f"[sample] {len(streams)} streams, {tot} windows planned (~{tot * self.page:,} items max)")
        for s in sorted(streams, key=lambda s: -s["alloc"]):
            self.log(f"  r/{s['subreddit']:<22} {s['kind']:<8} archive≈{s['total']:>10,}  windows={s['alloc']}")
        return streams

    def _kinds(self) -> list[str]:
        if self.kinds_override:
            return list(self.kinds_override)
        ks = self.cfg.get("seed.kinds", ["posts", "comments"]) or ["posts", "comments"]
        return ["post" if k.startswith(("post", "sub")) else "comment" for k in ks]

    # ------------------------------------------------------------ run
    def _fetch(self, s: dict, ts: int, phase: int, year: int) -> dict:
        endpoint = "/api/posts/search" if s["kind"] == "post" else "/api/comments/search"
        fields = POST_FIELDS if s["kind"] == "post" else COMMENT_FIELDS
        data = self.api.get(endpoint, {"subreddit": s["subreddit"], "after": ts, "before": s["end"],
                                       "sort": "asc", "limit": self.page, "fields": fields}, max_retries=2)
        items = data.get("data", []) if isinstance(data, dict) else (data or [])
        rows = [r for r in (normalise(x, s["kind"], self.source) for x in items)
                if r and not self.cfg.is_excluded_author(r["author"])]
        self.store.insert_items(rows)
        if s["kind"] == "post":
            meta = [(str(x.get("id")), int(x.get("num_comments") or 0)) for x in items if x.get("id")]
            if meta:
                self.store.con.executemany("INSERT OR REPLACE INTO post_meta VALUES (?, ?)", meta)
        stamps = sorted(int(float(x.get("created_utc") or 0)) for x in items)
        n = len(stamps)
        if n >= 2 and n >= self.page:
            density = (n - 1) / max(1, stamps[-1] - stamps[0])
        else:   # short page: we reached the end of the stream
            density = n / max(1, s["end"] - ts)
        self.store.con.execute("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?)",
                               [s["subreddit"], s["kind"], phase, year, ts, n,
                                stamps[0] if n else None, stamps[-1] if n else None, density])
        return {"n": n, "density": density}

    def _rand_ts(self, s: dict, year: int) -> int:
        ys, ye = year_bounds(year)
        lo, hi = max(s["start"], ys), min(s["end"], ye)
        return self.rng.randrange(lo, max(lo + 1, hi))

    def _execute(self, tasks_by_stream: list[list[tuple]], deadline: float, phase: int) -> int:
        done = 0
        for batch in zip_longest(*tasks_by_stream):
            for t in batch:
                if t is None:
                    continue
                if time.monotonic() > deadline:
                    self.log(f"  time budget reached during phase {phase} ({done} windows done)")
                    return done
                s, year = t
                try:
                    r = self._fetch(s, self._rand_ts(s, year), phase, year)
                    if phase == 1:
                        s.setdefault("probe", {})[year] = r["density"]
                except Exception as e:  # noqa: BLE001
                    self.log(f"  window failed r/{s['subreddit']} {s['kind']} {year}: {e}")
                done += 1
                if self.tick:
                    self.tick()
                if done % 50 == 0:
                    self.log(f"  ... phase {phase}: {done} windows, {self.store.count_items():,} items so far")
        return done

    def run(self, deadline: float) -> None:
        if not self.streams:
            self.plan()
        # phase 1: one probe per year (evenly spaced subset if the allocation is smaller)
        p1 = []
        for s in self.streams:
            years = list(range(year_of(s["start"]), year_of(s["end"] - 1) + 1))
            # probe every year, unless the allocation is small — then probe at most half of it
            k = len(years) if s["alloc"] >= 2 * len(years) else max(1, min(len(years), s["alloc"] // 2))
            if k == 1:
                chosen = [years[len(years) // 2]]
            else:
                chosen = [years[round(i * (len(years) - 1) / (k - 1))] for i in range(k)]
            s["years"], s["probed_years"] = years, sorted(set(chosen))
            p1.append([(s, y) for y in s["probed_years"]])
        n1 = self._execute(p1, deadline, 1)
        # volume estimate per year: density x seconds of that year inside the stream
        con = self.store.con
        con.execute("DELETE FROM volume_est")
        p2 = []
        for s in self.streams:
            probes = {y: d for y, d in (s.get("probe") or {}).items() if d is not None}
            vol = {}
            for y in s["years"]:
                if y in probes:
                    d = probes[y]
                elif probes:   # nearest probed year
                    d = probes[min(probes, key=lambda py: abs(py - y))]
                else:
                    d = 1.0
                ys, ye = year_bounds(y)
                vol[y] = d * max(0, min(s["end"], ye) - max(s["start"], ys))
                con.execute("INSERT INTO volume_est VALUES (?,?,?,?)", [s["subreddit"], s["kind"], y, vol[y]])
            remaining = max(0, s["alloc"] - len(probes))
            alloc = allocate(vol, remaining, 0)
            tasks = [(s, y) for y, k in alloc.items() for _ in range(k)]
            self.rng.shuffle(tasks)
            p2.append(tasks)
        n2 = self._execute(p2, deadline, 2)
        self.log(f"[sample] done: {n1} probe + {n2} volume-weighted windows, "
                 f"{self.store.count_items():,} items, {self.api.requests} API requests")
