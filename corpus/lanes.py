"""v8 engine: a self-tuning crawl that keeps the Gemini judge busy the whole time.

Routes ("lanes") to new accounts, each with its own queue:
  ask            pull threads that ask people to describe their psychosis or mania
  writer         pull the full history of a writer whose accounts score well
  thread         pull the reply thread under a well-scoring account
  post_sweep     a random page of posts from a seed community (finds writers nobody has linked to yet)
  comment_sweep  a random page of comments from a seed community
  search         title search, one community x phrase x year at a time, to find more ask-threads

After every job the new items are scored and each lane is credited with how much likely-diamond material it
produced per request (judged by the learner's predicted Gemini score). The next job goes to the lane with the
best recent yield, plus a little exploration, so effort shifts by itself as some routes run dry.

Judging runs alongside: the best unjudged candidates (by the learner's prediction, plus 15% random picks so it
keeps learning) are sent to Gemini continuously; screen scores of 7+ are re-graded by the strongest model.
Every few dozen judgments the learner retrains and every queue is re-ranked.
"""
from __future__ import annotations

import datetime as dt
import heapq
import math
import random
import re
import time
from collections import deque
from time import monotonic as _real_monotonic

from . import pipeline
from .config import Config
from .export import scrub_py
from .judge import CONFIRM_AT, Judge, JudgePool, store_judgment
from .learner import MIN_LABELS, QualityModel
from .nuggets import (ASK_TITLE, EXTRA_ASK_QUERIES, PSYCH_TERM, TITLE_QUERIES, Harvester, cached_score, score_new)
from .sources import COMMENT_FIELDS, POST_FIELDS, normalise
from .store import Store

LANES = {
    "ask": "ask-threads",
    "writer": "writer histories",
    "thread": "reply threads",
    "post_sweep": "post sweep",
    "comment_sweep": "comment sweep",
    "search": "title search",
    "hunt": "hidden-gem hunt",
}
SOURCES = {"ask": "harvest:thread", "writer": "snowball:writer", "thread": "snowball:thread",
           "post_sweep": "seed:post_sweep", "comment_sweep": "seed:comment_sweep", "search": "harvest:asks",
           "hunt": "hunt:offtopic"}
FOLLOW_AT = 6.0        # predicted/judged score that queues an account's writer and reply thread
JUDGE_FLOOR = 4.5      # predicted score below which a candidate is judged only as an exploration pick
EXPLORE = 0.15


class PQ:
    """Max-priority queue with re-prioritisation (lazy deletion)."""

    def __init__(self):
        self.heap: list = []
        self.best: dict = {}
        self.seq = 0

    def raise_to(self, key, prio: float) -> None:
        if prio > self.best.get(key, -1e9):
            self.set(key, prio)

    def set(self, key, prio: float) -> None:
        self.best[key] = prio
        self.seq += 1
        heapq.heappush(self.heap, (-prio, self.seq, key))

    def discard(self, key) -> None:
        self.best.pop(key, None)

    def pop(self):
        while self.heap:
            negp, _, key = heapq.heappop(self.heap)
            if self.best.get(key) == -negp:
                del self.best[key]
                return key, -negp
        return None

    def peek_prio(self) -> float | None:
        while self.heap:
            negp, _, key = self.heap[0]
            if self.best.get(key) == -negp:
                return -negp
            heapq.heappop(self.heap)
        return None

    def __len__(self) -> int:
        return len(self.best)


class LaneStats:
    def __init__(self):
        self.jobs = 0
        self.requests = 0
        self.items = 0
        self.reward = 0.0
        self.recent: deque = deque(maxlen=40)
        self.paused_until = 0.0
        self.fails = 0

    def window(self) -> tuple[float, float]:
        return sum(r for r, _ in self.recent), sum(c for _, c in self.recent)

    def yield_rate(self) -> float | None:
        r, c = self.window()
        return r / c if c else None


def _textkey(t: str) -> str:
    return re.sub(r"\W+", "", (t or "").lower())[:240]


def dup_keys(text: str, author: str | None, kind: str) -> list[str]:
    """Keys that catch cross-posts: the same writer's body (title aside) starting or ending the same way,
    or anyone's body matching at both ends. v8 judged one cross-posted story eight times."""
    x = text or ""
    nl = x.find("\n")
    if kind == "post" and 0 < nl < 200:
        x = x[nl + 1:]
    n = re.sub(r"[^a-z0-9]+", "", x.lower())
    if len(n) < 120:
        return ["F" + n] if len(n) >= 30 else []
    a = (author or "?").lower()
    return [f"{a}|A{n[:160]}", f"{a}|B{n[-160:]}", "AB" + n[:160] + n[-160:]]


class Engine:
    def __init__(self, cfg: Config, store: Store, api, harvester: Harvester, judge: Judge | None, *,
                 log=print, checkpoint=lambda force=False: None, max_items_per_user: int = 500,
                 workers: int = 2, keyword_search: bool = True, seed: int = 8, family_subs: list | None = None,
                 backlog=None, backlog_limit: int = 25000, regrade_old: bool = True, grade_share: float = 1.0,
                 hunt=None, hunt_share: float = 0.0):
        self.cfg, self.store, self.api, self.h, self.judge, self.log = cfg, store, api, harvester, judge, log
        self.backlog, self.backlog_limit, self.regrade_old = backlog, backlog_limit, regrade_old   # v10 bulk grading
        # v12 hybrid grading: the judge sees only the learner's top `grade_share` of candidates (1.0 = all of them)
        self.grade_share = max(0.01, min(1.0, float(grade_share)))
        self.judge_floor = JUDGE_FLOOR
        self.explore = EXPLORE if self.grade_share >= 1.0 else max(0.03, EXPLORE * self.grade_share)
        self.checkpoint = checkpoint
        # v13 hidden-gem hunt: keyword searches outside the mental-health subreddits, given a guaranteed share of jobs
        self.hunt = hunt
        self.hunt_share = max(0.0, min(0.9, float(hunt_share))) if hunt is not None else 0.0
        self.disclosers: dict = {}             # author -> priority, for first-person disclosers the hunt found
        self.cap = max_items_per_user
        self.keyword_search = keyword_search
        self.family_subs = list(family_subs or [])
        self.rng = random.Random(seed)
        self.model = QualityModel(log=log)
        self.pool = JudgePool(judge, workers=workers, log=log) if judge is not None and judge.available() else None
        self.max_inflight = max(1, workers) * 6
        self.seen: set = set()
        self.judged: dict = {}                 # key -> score (final)
        self.cands: dict = {}                  # key -> candidate dict with text (unjudged nuggets)
        self.cand_pq = PQ()
        self.inflight: set = set()
        self.confirm_q: deque = deque()
        self.retries: dict = {}
        self.textkeys: set = set()
        self.follow: dict = {}                 # key -> [author, thread_id, q] for nugget-ish items
        self.writers, self.threads = PQ(), PQ()
        self.ask_q: deque = deque()
        self.ask_refreshed = -1e9
        self.search_jobs: deque | None = None
        self.search_tries: dict = {}
        self.streams: dict = {}
        self.stats = {k: LaneStats() for k in LANES}
        self.judged_session = 0
        self.judged_by_stage = {"screen": 0, "confirm": 0}
        self.since_fit = 0
        self.t_start = _real_monotonic()
        self.ck_seconds = 0.0
        self.last_lane_log = _real_monotonic()
        self.done_writers = {k.split(":")[2] for (k,) in store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'hist:api:%:comment:done'").fetchall()}
        self.done_threads = {k[5:] for (k,) in store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'tree:%'").fetchall()}

    # ================================================================ start-up
    def start(self) -> None:
        """Score everything collected so far, train the learner on past judgments, and build the queues."""
        self.store.touched.clear()
        self.judged = {(k, i): float(s) for k, i, s in self.store.con.execute(
            "SELECT kind, id, score FROM judgments").fetchall()}
        scored = score_new(self.store, self.seen)
        self.retrain(force=True, announce=True)
        self.ingest(scored)
        self._set_floor()
        self.rebuild()
        self.log(f"[engine] {len(self.seen):,} items scored; {len(self.cands):,} unjudged diamond candidates; "
                 f"{len(self.writers):,} writers and {len(self.threads):,} threads queued; "
                 f"{len(self.judged):,} already judged")
        self.log("  " + self.model.summary())
        if self.grade_share < 1.0 and self.model.trained:
            self.log(f"  hybrid grading: only candidates the learner predicts at {self.judge_floor:.1f}+ go to the judge "
                     f"(its top {self.grade_share:.0%}), plus {self.explore:.0%} random picks to keep it honest")
        if self.judge is not None and self.judge.available():
            mode = (f"{self.pool.workers} background workers" if self.pool and self.pool.threaded
                    else "between downloads")
            self.log(f"  judge: {self.judge.describe()}, {mode}")
        if self.backlog is not None:
            try:
                self.backlog.kickoff(self, regrade_old=self.regrade_old, limit=self.backlog_limit)
            except Exception as e:  # noqa: BLE001 — bulk grading is a bonus; collecting carries on regardless
                self.log(f"  couldn't start bulk grading ({str(e)[:160]})")

    # ================================================================ scoring & queues
    def ingest(self, scored: list[dict]) -> float:
        """Add newly scored items to the queues; returns the lane reward (likely-diamond material found)."""
        nug = [d for d in scored if str(d.get("label", "")).startswith("nugget")]
        preds = self.model.predict(nug)
        reward = 0.1 * sum(1 for d in scored if d.get("label") == "gold dust")
        for d, p in zip(nug, preds):
            key = (d["kind"], d["id"])
            q = self.judged.get(key, p)
            d["pred"] = p
            reward += max(0.0, q - 5.0) / 5.0
            tid = d["id"] if d["kind"] == "post" else str(d.get("link_id") or "").replace("t3_", "")
            heur = d["label"] == "nugget" and d.get("diamond_pre", 0) >= 5.0
            self.follow[key] = [d.get("author"), tid, q, heur]
            if q >= FOLLOW_AT or (heur and not self.model.trained):
                self._push_writer(d.get("author"), q)
                self._push_thread(tid, q * 0.95)
            if d["label"] == "nugget" and key not in self.cands:
                tks = dup_keys(d.get("text", ""), d.get("author"), d["kind"])
                seen_before = any(tk in self.textkeys for tk in tks)
                self.textkeys.update(tks)
                if key in self.judged or seen_before:
                    continue                    # already judged, or a cross-post of something already queued
                c = {k: d[k] for k in ("kind", "id", "diamond_pre", "label", "words", "source", "subreddit")}
                c.update(text=d.get("text", ""), pred=p, **{k: d.get(k) for k in (
                    "n_hindsight", "n_narrative", "recovery", "experience", "onset", "insight", "active", "carer",
                    "core")})
                self.cands[key] = c
                self.cand_pq.set(key, p)
        return reward

    def _push_writer(self, author, q: float) -> None:
        if author and author not in self.done_writers and not self.cfg.is_excluded_author(author):
            self.writers.raise_to(author, q)

    def _push_thread(self, tid, q: float) -> None:
        if tid and tid not in self.done_threads:
            self.threads.raise_to(tid, q)

    def rebuild(self) -> None:
        """Re-rank every queue from current predictions and judgments (judged-low accounts drop back)."""
        wbest: dict = {}
        tbest: dict = {}
        for key, (author, tid, q, heur) in self.follow.items():
            q = self.judged.get(key, q)
            if q >= FOLLOW_AT or (heur and key not in self.judged and not self.model.trained):
                if author and q > wbest.get(author, -1):
                    wbest[author] = q
                if tid and q * 0.95 > tbest.get(tid, -1):
                    tbest[tid] = q * 0.95
        self.writers, self.threads = PQ(), PQ()
        for a, q in wbest.items():
            self._push_writer(a, q)
        for a, q in self.disclosers.items():
            self._push_writer(a, q)
        for t, q in tbest.items():
            self._push_thread(t, q)
        self.cand_pq = PQ()
        for key, c in self.cands.items():
            self.cand_pq.set(key, c["pred"])

    def retrain(self, force: bool = False, announce: bool = False) -> None:
        n = len(self.judged)
        if n < MIN_LABELS or (not force and self.since_fit < max(30, int(0.15 * n))):
            return
        rows = self.store.con.execute("""
            SELECT j.kind, j.id, j.score, j.onset, j.insight, j.phenomenology, j.articulacy, j.severity,
                   coalesce(i.title || chr(10) || chr(10), '') || coalesce(i.body, '')
            FROM judgments j JOIN items i ON i.kind = j.kind AND i.id = j.id""").fetchall()
        ds, ys, subs, sev = [], [], [], []
        for kind, id_, score, o, ins, ph, ar, sv, text in rows:
            d = dict(cached_score(self.store, kind, id_, text))
            d.update(kind=kind, id=id_, text=text)
            ds.append(d)
            ys.append(float(score))
            subs.append([float(v or 0) for v in (o, ins, ph, ar)])
            sev.append(None if sv is None else float(sv))
        # unjudged candidates shape the vocabulary and latent topics (their scores are not used: there are none)
        pool = [c.get("text", "") for c in self.cands.values()]
        if len(pool) > 4000:
            pool = self.rng.sample(pool, 4000)
        try:
            ok = self.model.fit(ds, ys, subs=subs, unlabelled=pool, sev=sev)
        except Exception as e:  # noqa: BLE001 — never let the learner stop the run
            self.log(f"  learner failed to train ({str(e)[:80]}); keeping the previous ranking")
            return
        self.since_fit = 0
        if not ok:
            return
        keys = list(self.cands)
        cand_preds = self.model.predict([self.cands[k] for k in keys])
        for key, p in zip(keys, cand_preds):
            self.cands[key]["pred"] = p
            if key in self.follow:
                self.follow[key][2] = p
        self._judged_preds = []
        if self.grade_share < 1.0:
            try:
                self._judged_preds = list(self.model.predict(ds))
            except Exception:  # noqa: BLE001
                self._judged_preds = []
        self._set_floor(cand_preds)
        if not announce:
            self.log("  " + self.model.summary())
            self.rebuild()

    def _set_floor(self, cand_preds=None) -> None:
        """Hybrid grading: the predicted score above which a candidate goes to the judge, set so that about
        `grade_share` of every candidate seen (judged or waiting) clears it."""
        if self.grade_share >= 1.0 or not self.model.trained:
            self.judge_floor = JUDGE_FLOOR
            return
        import numpy as np
        try:
            if cand_preds is None:
                cand_preds = [c.get("pred", 0.0) for c in self.cands.values()]
            allp = np.asarray(list(cand_preds) + list(getattr(self, "_judged_preds", [])), float)
            if len(allp) >= 20:
                self.judge_floor = max(JUDGE_FLOOR, float(np.quantile(allp, 1.0 - self.grade_share)))
        except Exception:  # noqa: BLE001 — keep the previous floor
            pass

    # ================================================================ judging
    def _next_candidate(self):
        if self.confirm_q:
            return self.confirm_q.popleft(), "confirm"
        if self.cands and self.rng.random() < self.explore:
            for _ in range(20):
                key = self.rng.choice(tuple(self.cands))
                c = self.cands[key]
                if key not in self.inflight and c.get("diamond_pre", 0) >= 2.0:
                    self.cand_pq.discard(key)
                    return c, "screen"
        while True:
            top = self.cand_pq.pop()
            if top is None:
                return None, None
            key, prio = top
            if key in self.cands and key not in self.inflight and key not in self.judged:
                if prio < self.judge_floor and self.model.trained:
                    self.cand_pq.set(key, prio)      # not worth judging yet; leave for exploration
                    return None, None
                return self.cands[key], "screen"

    def _prepare(self, c: dict) -> dict:
        c["judge_text"] = scrub_py(c.get("text", ""))
        return c

    def _record(self, c: dict, stage: str, r: dict | None) -> None:
        key = (c["kind"], c["id"])
        self.inflight.discard(key)
        if r is None and not self.judge.available():
            # the judge is paused (usage limit or outage), not unhappy with this post: queue it again as is
            if key in self.cands:
                if stage == "confirm" and self.judge.has_confirm:
                    self.inflight.add(key)
                    self.confirm_q.append(c)
                elif stage == "screen":
                    self.cand_pq.set(key, c.get("pred", 0.0))
            return
        if r is None:
            n = self.retries.get(key, 0) + 1
            self.retries[key] = n
            if n <= 2 and key in self.cands:
                if stage == "confirm":
                    self.inflight.add(key)
                    self.confirm_q.append(c)
                else:
                    self.cand_pq.set(key, c.get("pred", 0.0))
            else:
                self.cands.pop(key, None)       # gave up on it (the screen score, if any, stands)
            return
        screen = c.get("screen_score") if stage == "confirm" else r["score"]
        store_judgment(self.store, c, r, stage, screen)
        self.judged[key] = r["score"]
        self.judged_session += 1
        self.judged_by_stage[stage] = self.judged_by_stage.get(stage, 0) + 1
        self.since_fit += 1
        if key in self.follow:
            self.follow[key][2] = r["score"]
            if r["score"] >= FOLLOW_AT:
                self._push_writer(self.follow[key][0], r["score"] * 1.1)
                self._push_thread(self.follow[key][1], r["score"] * 1.05)
        if stage == "screen" and self.judge.has_confirm and r["score"] >= CONFIRM_AT:
            c["screen_score"] = r["score"]
            self.inflight.add(key)              # keep it out of the screening queue until confirmed
            self.confirm_q.append(c)
            return
        self.cands.pop(key, None)

    def service_judge(self, sync_budget: int = 1) -> None:
        """Top up the background judge, store finished results; in synchronous mode judge a little now."""
        if self.judge is None:
            return
        if self.backlog is not None:
            try:
                self.backlog.poll_into(self)
            except Exception as e:  # noqa: BLE001
                self.log(f"  bulk grading check failed ({str(e)[:120]})")
        if self.pool is not None:
            for c, stage, r in self.pool.poll():
                self._record(c, stage, r)
        if not self.judge.available():
            return
        if self.pool is not None and self.pool.threaded:
            while self.pool.inflight < self.max_inflight:
                c, stage = self._next_candidate()
                if c is None:
                    break
                key = (c["kind"], c["id"])
                self.inflight.add(key)
                self.pool.submit(self._prepare(c), stage)
            return
        for _ in range(sync_budget):
            c, stage = self._next_candidate()
            if c is None:
                return
            key = (c["kind"], c["id"])
            self.inflight.add(key)
            r = self.judge.rate(self._prepare(c)["judge_text"], stage=stage)
            self._record(c, stage, r)
            if not self.judge.available():
                return

    # ================================================================ lanes
    def _available(self, lane: str) -> bool:
        st = self.stats[lane]
        if _real_monotonic() < st.paused_until:
            return False
        if lane == "writer":
            return len(self.writers) > 0
        if lane == "thread":
            return len(self.threads) > 0
        if lane == "ask":
            since = _real_monotonic() - self.ask_refreshed
            if (not self.ask_q and since > 300) or since > 1200:
                self._refresh_ask()
            return bool(self.ask_q)
        if lane in ("post_sweep", "comment_sweep"):
            return self._ensure_streams("post" if lane == "post_sweep" else "comment")
        if lane == "hunt":
            if self.hunt is None or self.hunt_share <= 0:
                return False
            try:
                return self.hunt.available()
            except Exception as e:  # noqa: BLE001 — the hunt is an extra
                self.log(f"  hidden-gem hunt unavailable ({str(e)[:80]})")
                self.hunt = None
                return False
        if lane == "search":
            if not self.keyword_search:
                return False
            if self.search_jobs is None:
                self._plan_search()
            return bool(self.search_jobs)
        return False

    def choose(self) -> str | None:
        avail = [l for l in LANES if self._available(l)]
        if not avail:
            return None
        if "hunt" in avail and self.rng.random() < self.hunt_share:
            return "hunt"                     # guaranteed share: hidden gems are rare, so the bandit would starve it
        untried = [l for l in avail if self.stats[l].jobs < 3]
        if untried:
            return min(untried, key=lambda l: self.stats[l].jobs)
        tot_r = sum(self.stats[l].window()[0] for l in LANES)
        tot_c = sum(self.stats[l].window()[1] for l in LANES)
        gm = (tot_r / tot_c) if tot_c else 0.5
        gm = max(gm, 0.05)
        n_all = sum(self.stats[l].jobs for l in LANES)

        def score(l):
            r, c = self.stats[l].window()
            return (r + 2 * gm) / (c + 2) + 0.35 * gm * math.sqrt(math.log(n_all + 1) / (self.stats[l].jobs + 1))
        return max(avail, key=score)

    def _refresh_ask(self) -> None:
        self.ask_refreshed = _real_monotonic()
        try:
            cands = self.h.candidate_threads(any_sub=True)
        except Exception as e:  # noqa: BLE001
            self.log(f"  couldn't list ask-threads ({str(e)[:60]})")
            cands = []
        self.ask_q = deque(c for c in cands if c[0] not in self.done_threads)

    def _ensure_streams(self, kind: str) -> bool:
        if kind in self.streams:
            return bool(self.streams[kind])
        rows = self.store.con.execute(
            "SELECT subreddit, seed_group, start_ts, end_ts, archive_total FROM streams WHERE kind = ?",
            [kind]).fetchall()
        groups = self.cfg.seed_subs()
        wanted = {s.lower(): g for g, subs in groups.items() for s in subs}
        for s_ in self.family_subs:                 # family and partners' communities, sampled lightly
            wanted.setdefault(s_.lower(), "family")
        have = {r[0].lower() for r in rows}
        after, before, *_ = self.cfg.date_bounds()
        before = min(before, int(time.time()))
        for sub, grp in wanted.items():
            if sub in have:
                continue
            try:
                info = self.api.subreddit_info(sub) or {}
            except Exception:  # noqa: BLE001
                info = {}
            if not info:
                continue
            meta = info.get("_meta") or {}
            n_key, e_key = ("num_posts", "earliest_post") if kind == "post" else ("num_comments", "earliest_comment")
            start = max(after, int(meta.get(e_key) or info.get("created_utc") or after))
            if start >= before:
                continue
            name = info.get("display_name") or sub
            self.store.con.execute("INSERT INTO streams VALUES (?,?,?,?,?,?,?)",
                                   [name, grp, kind, start, before, int(meta.get(n_key) or 0), 0])
            rows.append((name, grp, start, before, int(meta.get(n_key) or 0)))
        vol = {}
        for sub, k, y, est in self.store.con.execute(
                "SELECT subreddit, kind, year, est_items FROM volume_est WHERE kind = ?", [kind]).fetchall():
            vol.setdefault(sub.lower(), {})[int(y)] = float(est or 0)
        out = []
        lab_total = sum(r[4] or 1 for r in rows if r[1] not in ("unlabelled_test", "family")) or 1
        for sub, grp, start, end, total in rows:
            if sub.lower() not in wanted:
                continue
            w = (0.01 * lab_total if grp == "unlabelled_test" else min(total or 1, 0.05 * lab_total) if grp == "family"
                 else (total or 1))
            out.append({"subreddit": sub, "group": grp, "start": int(start), "end": int(end), "w": float(w),
                        "years": vol.get(sub.lower(), {})})
        self.streams[kind] = out
        if not out:
            self.stats["post_sweep" if kind == "post" else "comment_sweep"].paused_until = _real_monotonic() + 1200
            self.streams.pop(kind)
        return bool(out)

    def _rand_ts(self, s: dict) -> int:
        ys = {y: w for y, w in s["years"].items() if w > 0}
        if ys:
            y = self.rng.choices(list(ys), weights=list(ys.values()))[0]
            lo = max(s["start"], int(dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc).timestamp()))
            hi = min(s["end"], int(dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp()))
            if hi > lo:
                return self.rng.randrange(lo, hi)
        # no volume estimate: activity grows over time, so lean towards later years (linear ramp)
        return int(s["start"] + (s["end"] - s["start"]) * math.sqrt(self.rng.random()))

    def _plan_search(self) -> None:
        jobs = []
        now_y = dt.datetime.now(dt.timezone.utc).year
        after, before, *_ = self.cfg.date_bounds()
        y0 = dt.datetime.fromtimestamp(after, dt.timezone.utc).year
        y1 = min(now_y, dt.datetime.fromtimestamp(before - 1, dt.timezone.utc).year)
        for tier, (queries, subs) in enumerate(((TITLE_QUERIES, self.h.subs), (EXTRA_ASK_QUERIES, self.h.extra_subs))):
            for qi, q in enumerate(queries):
                for sub in subs:
                    for y in range(max(y0, 2008), y1 + 1):
                        if self.store.get_state(f"tsearch:{sub.lower()}:{q}:{y}"):
                            continue
                        # common phrases and recent years first, with some shuffle
                        prio = qi * 0.6 + tier * 2 + (y1 - y) * 0.15 + self.rng.random() * 2
                        jobs.append((prio, sub, q, y))
        jobs.sort()
        self.search_jobs = deque((s, q, y) for _, s, q, y in jobs)

    # ---------------------------------------------------------------- jobs
    def _job(self, lane: str, deadline: float) -> tuple[float, int]:
        """Run one job; returns (extra reward, items inserted)."""
        before = self.store.count_items()
        extra = 0.0
        if lane == "ask":
            pid, sub, nc = self.ask_q.popleft()
            while pid in self.done_threads and self.ask_q:
                pid, sub, nc = self.ask_q.popleft()
            if pid in self.done_threads:
                return 0.0, 0
            self.h.pull_tree(pid, source=SOURCES["ask"])
            self.done_threads.add(pid)
            self.threads.discard(pid)
        elif lane == "thread":
            tid, _ = self.threads.pop()
            self.h.pull_tree(tid, source=SOURCES["thread"])
            self.done_threads.add(tid)
        elif lane == "writer":
            a, _ = self.writers.pop()
            pipeline.histories(self.cfg, self.store, "api", None, deadline=deadline, api=self.api, authors=[a],
                               source="hunt:writer" if a in self.disclosers else SOURCES["writer"], tick=None,
                               cap_override=self.cap, quiet=True)
            self.done_writers.add(a)
        elif lane in ("post_sweep", "comment_sweep"):
            self._sweep("post" if lane == "post_sweep" else "comment")
        elif lane == "search":
            extra = self._search_one()
        elif lane == "hunt":
            extra = self._hunt_one()
        return extra, self.store.count_items() - before

    def _hunt_one(self) -> float:
        from .hunt import DISCLOSER_PRIO
        rows, _ = self.hunt.step()
        new = 0
        for a in set(self.hunt.disclosers(rows)):
            if a in self.done_writers or a in self.disclosers or self.cfg.is_excluded_author(a):
                continue
            self.disclosers[a] = DISCLOSER_PRIO
            self._push_writer(a, DISCLOSER_PRIO)
            new += 1
        self.disclosers_found = getattr(self, "disclosers_found", 0) + new
        w = self.stats["writer"]
        rate = w.yield_rate()
        per_writer = (rate * (w.window()[1] / max(1, len(w.recent)))) if rate is not None else 0.5
        return 0.3 * new * per_writer            # credit: histories it queued, valued below a sure writer

    def _sweep(self, kind: str) -> None:
        streams = self.streams[kind]
        s = self.rng.choices(streams, weights=[x["w"] for x in streams])[0]
        ts = self._rand_ts(s)
        endpoint = "/api/posts/search" if kind == "post" else "/api/comments/search"
        try:
            data = self.api.get(endpoint, {"subreddit": s["subreddit"], "after": ts, "before": s["end"], "sort": "asc",
                                           "limit": 100, "fields": POST_FIELDS if kind == "post" else COMMENT_FIELDS},
                                max_retries=2)
        except Exception as e:  # noqa: BLE001
            self.log(f"  sweep window skipped (r/{s['subreddit']} {kind}s: {str(e)[:60]})")
            return
        items = data.get("data", []) if isinstance(data, dict) else (data or [])
        src = SOURCES["post_sweep" if kind == "post" else "comment_sweep"]
        rows = [r for r in (normalise(x, kind, src) for x in items) if r and not self.cfg.is_excluded_author(r["author"])]
        self.store.insert_items(rows)
        if kind == "post":
            meta = [(str(x.get("id")), int(x.get("num_comments") or 0)) for x in items if x.get("id")]
            if meta:
                self.store.con.executemany("INSERT OR REPLACE INTO post_meta VALUES (?, ?)", meta)
            self._note_ask_candidates(items, s["subreddit"])
        stamps = sorted(int(float(x.get("created_utc") or 0)) for x in items)
        n = len(stamps)
        y = dt.datetime.fromtimestamp(ts, dt.timezone.utc).year
        dens = ((n - 1) / max(1, stamps[-1] - stamps[0])) if n >= 2 else n / max(1, s["end"] - ts)
        self.store.con.execute("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?)",
                               [s["subreddit"], kind, 3, y, ts, n, stamps[0] if n else None,
                                stamps[-1] if n else None, dens])

    def _note_ask_candidates(self, items: list, sub: str) -> int:
        """Queue any new ask-threads among freshly fetched posts; returns how many."""
        extra = {s.lower() for s in self.h.extra_subs}
        n = 0
        for x in items:
            pid, title, nc = str(x.get("id") or ""), x.get("title") or "", int(x.get("num_comments") or 0)
            if not pid or pid in self.done_threads or not ASK_TITLE.search(title) or nc < 5:
                continue
            if (x.get("subreddit") or sub or "").lower() in extra and not PSYCH_TERM.search(title):
                continue
            if any(c[0] == pid for c in self.ask_q):
                continue
            self.ask_q.appendleft((pid, x.get("subreddit") or sub, nc))
            n += 1
        return n

    def _search_one(self) -> float:
        sub, q, y = self.search_jobs.popleft()
        st = self.stats["search"]
        ys = int(dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        ye = int(dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp())
        try:
            data = self.api.get("/api/posts/search", {"subreddit": sub, "title": q, "after": ys, "before": ye,
                                                      "limit": 100, "fields": POST_FIELDS}, max_retries=1)
        except Exception:  # noqa: BLE001 — full-text search often times out; try again later, quietly
            k = (sub, q, y)
            self.search_tries[k] = self.search_tries.get(k, 0) + 1
            if self.search_tries[k] < 3:
                self.search_jobs.append(k)
            st.fails += 1
            if st.fails >= 6:
                st.fails = 0
                st.paused_until = _real_monotonic() + 1200
                self.log("  title search keeps timing out; pausing it for 20 min")
            return 0.0
        st.fails = 0
        self.store.set_state(f"tsearch:{sub.lower()}:{q}:{y}", "1")
        items = data.get("data", []) if isinstance(data, dict) else (data or [])
        found = self._note_ask_candidates(items, sub)
        self.h._insert_posts(items, SOURCES["search"])
        ask_rate = self.stats["ask"].yield_rate()
        per_thread = (ask_rate * (self.stats["ask"].window()[1] / max(1, len(self.stats["ask"].recent)))
                      if ask_rate is not None else 1.0)
        return found * per_thread           # credit: the ask-threads it found, valued at what ask-threads yield

    # ================================================================ main loop
    def tick(self) -> None:
        self.service_judge()
        t = _real_monotonic()
        self.checkpoint()
        self.ck_seconds += _real_monotonic() - t

    def run(self, collect_until: float, judge_until: float) -> None:
        self.start()
        self.h.tick = self.tick
        while time.monotonic() < collect_until and not getattr(self, "stop_collect", False):
            lane = self.choose()
            if lane is None:
                self.log("[engine] nothing left to collect")
                break
            req0, t0, ck0 = self.api.requests, _real_monotonic(), self.ck_seconds
            try:
                extra, n_new = self._job(lane, collect_until)
            except Exception as e:  # noqa: BLE001 — one bad job shouldn't end the run
                self.log(f"  {LANES[lane]} job failed ({str(e)[:80]})")
                extra, n_new = 0.0, 0
            keys, self.store.touched = self.store.touched, []
            reward = self.ingest(score_new(self.store, self.seen, keys=keys)) + extra
            elapsed = max(0.0, _real_monotonic() - t0 - (self.ck_seconds - ck0))
            cost = max(self.api.requests - req0, elapsed / 4.0, 0.5)
            st = self.stats[lane]
            st.jobs += 1
            st.requests += self.api.requests - req0
            st.items += n_new
            st.reward += reward
            st.recent.append((reward, cost))
            self.service_judge()
            self.retrain()
            self.tick()
            if _real_monotonic() - self.last_lane_log > 1800:
                self.last_lane_log = _real_monotonic()
                self.log("[engine] " + self.lane_line())
        # wrap-up: judging only
        self.log(f"[engine] collection finished; judging until the end ({len(self.cands):,} candidates left)")
        while time.monotonic() < judge_until and self.judge is not None and \
                ((self.judge.available() and (self.cands or self.confirm_q)) or self._batches_pending()):
            before = self.judged_session
            self.service_judge(sync_budget=1)
            if self.judged_session == before:
                if self.pool is None or not self.pool.threaded or self.pool.inflight == 0:
                    if not self.confirm_q and self._peek_none():
                        if not self._batches_pending():
                            break
                        time.sleep(20)          # waiting on a Claude batch: check back shortly
                time.sleep(0.05)
            self.tick()
        if self.pool is not None and self.pool.threaded:
            for c, stage, r in self.pool.wait(60):
                self._record(c, stage, r)

    def _batches_pending(self) -> bool:
        return self.backlog is not None and bool(self.backlog.pending)

    def _peek_none(self) -> bool:
        return self.cand_pq.peek_prio() is None or (self.model.trained and self.cand_pq.peek_prio() < self.judge_floor)

    # ================================================================ reporting
    def lane_line(self) -> str:
        parts = []
        for l, name in LANES.items():
            st = self.stats[l]
            if st.jobs:
                y = st.yield_rate()
                parts.append(f"{name} {y:.2f}" if y is not None else name)
        return "yield per request (recent): " + " · ".join(parts) if parts else "no jobs yet"

    def judge_rate(self) -> float:
        hrs = max(1e-6, (_real_monotonic() - self.t_start) / 3600)
        return self.judged_session / hrs

    def summary_lines(self) -> list[str]:
        out = ["# Run summary", "", "## Routes", "",
               "| route | jobs | archive requests | new items | likely-diamond yield per request (all / recent) |",
               "|---|---|---|---|---|"]
        for l, name in LANES.items():
            st = self.stats[l]
            if not st.jobs:
                continue
            allr = st.reward / max(1, st.requests) if st.requests else 0.0
            rec = st.yield_rate()
            out.append(f"| {name} | {st.jobs:,} | {st.requests:,} | {st.items:,} | {allr:.2f} / "
                       f"{'–' if rec is None else f'{rec:.2f}'} |")
        con = self.store.con
        if self.hunt is not None and self.stats["hunt"].jobs:
            out += ["", "## Hidden-gem hunt (outside the mental-health subreddits)", "",
                    f"- searches run: {self.stats['hunt'].jobs:,}; hits stored: {self.stats['hunt'].items:,}; "
                    f"first-person disclosers whose histories were queued: {getattr(self, 'disclosers_found', 0):,}",
                    f"- most hits this session: {self.hunt.report() or '–'}"]
            try:
                rows = con.execute("SELECT subreddit, count(*) FROM items WHERE source LIKE 'hunt:%' "
                                   "GROUP BY 1 ORDER BY 2 DESC LIMIT 15").fetchall()
                out.append("- hits by subreddit, all sessions: " + ", ".join(f"r/{a} {n:,}" for a, n in rows))
            except Exception:  # noqa: BLE001
                pass
        out += ["", "## Judging", "",
                f"- judged this session: {self.judged_session:,} ({self.judge_rate():.0f}/hour); "
                f"screen {self.judged_by_stage.get('screen', 0):,}, confirm {self.judged_by_stage.get('confirm', 0):,}",
                f"- judge: {self.judge.describe() if self.judge else 'none'}; "
                f"mode: {'background threads' if self.pool and self.pool.threaded else 'between downloads'}",
                f"- unjudged candidates waiting: {len(self.cands):,}",
                f"- {self.model.summary()}"]
        hist = con.execute("SELECT floor(score)::INT AS s, count(*) FROM judgments GROUP BY 1 ORDER BY 1").fetchall()
        out.append("- score histogram: " + ", ".join(f"{s}: {n}" for s, n in hist))
        for title, sql in (
                ("Diamonds (9+) by route", "SELECT coalesce(i.source,'?'), count(*) FROM judgments j JOIN items i "
                                           "USING (kind, id) WHERE j.score >= 9 GROUP BY 1 ORDER BY 2 DESC"),
                ("Diamonds (9+) by stance", "SELECT coalesce(nullif(stance,''),'(not recorded)'), count(*) "
                                            "FROM judgments WHERE score >= 9 GROUP BY 1 ORDER BY 2 DESC"),
                ("Diamonds (9+) by community", "SELECT i.subreddit, count(*) FROM judgments j JOIN items i "
                                               "USING (kind, id) WHERE j.score >= 9 GROUP BY 1 ORDER BY 2 DESC LIMIT 12"),
                ("Judged posts by route: count, mean score, share 8+",
                 "SELECT coalesce(i.source,'?'), count(*), round(avg(j.score), 2), "
                 "round(avg((j.score >= 8)::INT), 3) FROM judgments j JOIN items i USING (kind, id) "
                 "GROUP BY 1 ORDER BY 2 DESC")):
            out += ["", f"## {title}", ""]
            for row in con.execute(sql).fetchall():
                out.append("- " + " · ".join(str(v) for v in row))
        out += ["", "## Items by route", ""]
        for s, n in con.execute("SELECT source, count(*) FROM items GROUP BY 1 ORDER BY 2 DESC").fetchall():
            out.append(f"- {s}: {n:,}")
        return out
