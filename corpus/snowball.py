"""Quality snowball: a best-first crawl that grows from the best accounts found so far.

Every strong nugget or diamond candidate puts two jobs on a priority queue, ranked by how good it is:
  writer  — pull the writer's full history (insightful writers usually have more)
  thread  — pull the full reply thread under it (where other people share their own experiences,
            which brings in new writers)
After each job, only the newly collected items are scored, and their best ones queue more jobs.
Judge ratings (when available) raise the priority of whatever a diamond leads to.
"""
from __future__ import annotations

import heapq
import time

from . import pipeline
from .config import Config
from .nuggets import Harvester, score_new
from .store import Store

MIN_PRE = 5.0          # diamond_pre needed to expand an item that isn't labelled "nugget"


class QualitySnowball:
    def __init__(self, cfg: Config, store: Store, api, harvester: Harvester, *, max_items_per_user: int = 500,
                 tick=None, log=print):
        self.cfg, self.store, self.api, self.h, self.log = cfg, store, api, harvester, log
        self.cap = max_items_per_user
        self.tick = tick or (lambda: None)
        self.heap: list[tuple] = []
        self.best: dict[tuple, float] = {}
        self.seq = 0
        self.seen: set = set()
        self.seeded = False
        self.judged_seen = 0
        self.stats = {"writer": 0, "thread": 0, "new_writers": 0}
        self.known_writers: set[str] = set()
        self._done_writers = {k.split(":")[2] for (k,) in store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'hist:api:%:comment:done'").fetchall()}
        self._done_threads = {k[5:] for (k,) in store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'tree:%'").fetchall()}

    # ------------------------------------------------------------ queue
    def _push(self, kind: str, key: str, priority: float) -> None:
        if not key or priority <= 0:
            return
        if kind == "writer" and (key in self._done_writers or self.cfg.is_excluded_author(key)):
            return
        if kind == "thread" and key in self._done_threads:
            return
        if priority > self.best.get((kind, key), -1.0):
            self.best[(kind, key)] = priority
            self.seq += 1
            heapq.heappush(self.heap, (-priority, self.seq, kind, key))

    def _quality(self, d: dict) -> float:
        return max(0.0, float(d.get("diamond_pre", 0.0)))

    def ingest(self, scored: list[dict]) -> None:
        for d in scored:
            if not (d.get("label") == "nugget" or d.get("diamond_pre", 0) >= MIN_PRE):
                continue
            q = self._quality(d)
            a = d.get("author")
            if a and a not in self.known_writers:
                self.known_writers.add(a)
                self.stats["new_writers"] += 1
            self._push("writer", a, q)
            tid = d["id"] if d["kind"] == "post" else str(d.get("link_id") or "").replace("t3_", "")
            self._push("thread", tid, q * 0.95)

    def boost_from_judgments(self) -> None:
        """Re-rank jobs that lead from judged accounts: a 9/10 diamond outranks any unjudged candidate."""
        rows = self.store.con.execute("""
            SELECT j.score, i.author, i.kind, i.id, i.link_id FROM judgments j
            JOIN items i ON i.kind = j.kind AND i.id = j.id
            ORDER BY j.judged_at LIMIT 100000 OFFSET ?""", [self.judged_seen]).fetchall()
        self.judged_seen += len(rows)
        for score, author, kind, id_, link_id in rows:
            q = float(score) * 1.1          # judge 10 -> 11, above any heuristic score
            self._push("writer", author, q)
            self._push("thread", id_ if kind == "post" else str(link_id or "").replace("t3_", ""), q * 0.95)

    # ------------------------------------------------------------ run
    def seed(self) -> None:
        scored = score_new(self.store, self.seen)
        self.seeded = True
        self.ingest(scored)
        self.boost_from_judgments()
        self.log(f"[snowball] seeded {len(self.heap):,} jobs from {sum(1 for d in scored if d.get('label') == 'nugget'):,} "
                 f"nuggets ({len(self.known_writers):,} writers)")

    def _pop(self):
        while self.heap:
            negp, _, kind, key = heapq.heappop(self.heap)
            if self.best.get((kind, key)) == -negp:
                del self.best[(kind, key)]
                return -negp, kind, key
        return None

    def step(self, deadline: float) -> bool:
        job = self._pop()
        if job is None:
            return False
        prio, kind, key = job
        self.tick()
        if kind == "writer":
            pipeline.histories(self.cfg, self.store, "api", None, deadline=deadline, api=self.api, authors=[key],
                               source="snowball:writer", tick=None, cap_override=self.cap, quiet=True)
            self._done_writers.add(key)
        else:
            self.h.pull_tree(key, source="snowball:thread")
            self._done_threads.add(key)
        self.stats[kind] += 1
        new = score_new(self.store, self.seen)
        self.ingest(new)
        return True

    def run(self, deadline: float) -> None:
        if not self.seeded:
            self.seed()
        n = 0
        while time.monotonic() < deadline:
            if not self.step(deadline):
                self.log("[snowball] queue empty")
                break
            n += 1
            if n % 10 == 0:
                self.boost_from_judgments()
            if n % 25 == 0:
                self.log(f"[snowball] {self.stats['writer']} writers + {self.stats['thread']} threads pulled; "
                         f"{len(self.heap):,} jobs queued; {self.stats['new_writers']:,} writers discovered")
        self.log(f"[snowball] done: {self.stats['writer']} writer histories, {self.stats['thread']} threads, "
                 f"{self.stats['new_writers']:,} writers discovered in total")
