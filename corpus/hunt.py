"""v13 hidden-gem hunt: first-person accounts of psychosis or mania posted OUTSIDE the mental-health subreddits.

The other routes start from the mental-health communities and spread out from there (writer histories, reply
threads). They can never reach the person who has never posted in one: the physicist who wrote about their manic
episode once in r/AskAcademia, the engineer whose only account of a psychotic break sits in r/offmychest, the new
mother in r/beyondthebump, the ChatGPT user who realised afterwards it had been psychosis.

The hunt asks the archive's keyword search for disclosure phrases, bundled with OR so one request covers many:
  1. across all of Reddit at once, a year at a time, if the archive allows it (tried once, quietly dropped if not)
  2. inside ~130 off-topic subreddits (science, fringe physics, conspiracy, spirituality, AI chatbots, drugs,
     confession, parenting, creative, work, military), posts and, where the archive supports it, comments
Every writer whose hit reads as a first-person disclosure, outside the mental-health subreddits, has their whole
posting history queued next (the "discloser" follow-up), because the long account is often somewhere else.

Each finished search is remembered in the database, so a resumed run picks up where it stopped.
"""
from __future__ import annotations

import datetime as dt
import random
import re
import time
import zlib

from .sources import COMMENT_FIELDS, POST_FIELDS, normalise

SOURCE = "hunt:offtopic"
SOURCE_GLOBAL = "hunt:global"

# OR-bundles of quoted phrases (the archive's keyword syntax: "a phrase" OR "another"). Split into single phrases
# automatically if the archive ever refuses OR.
BUNDLES = {
    "psychosis": ['"my psychosis"', '"psychotic episode"', '"psychotic break"', '"was psychotic"',
                  '"became psychotic"', '"went psychotic"', '"drug induced psychosis"', '"first episode psychosis"'],
    "schizophrenia": ['"my schizophrenia"', '"have schizophrenia"', '"diagnosed with schizophrenia"',
                      '"schizoaffective"', '"paranoid schizophrenic"', '"had schizophrenia"'],
    "mania": ['"manic episode"', '"full blown mania"', '"was manic"', '"bipolar 1"', '"bipolar type 1"',
              '"manic psychosis"', '"postpartum psychosis"'],
    "hindsight": ['"thought I was god"', '"thought I was jesus"', '"believed I was chosen"', '"the voices told me"',
                  '"hearing voices"', '"my delusions"', '"realized it was psychosis"', '"realised it was psychosis"'],
    "aftermath": ['"psych ward"', '"involuntarily committed"', '"involuntary hold"', '"antipsychotics"',
                  '"clozapine"', '"mental hospital"'],
}
BUNDLE_ORDER = ["psychosis", "hindsight", "mania", "schizophrenia", "aftermath"]

# Off-topic subreddits by group (order = priority). Comments are searched only where marked with *: the archive's
# comment keyword search is slow and refuses very busy subreddits, so the big ones get posts only.
GROUPS = {
    "science & academia": "neuroscience* Physics AskPhysics* HypotheticalPhysics* TheoreticalPhysics* AskAcademia* "
                          "PhD* GradSchool* AskScience science math* mathematics philosophy askphilosophy* "
                          "cogsci* psychology* labrats* biology chemistry compsci MachineLearning engineering "
                          "AskEngineers* Futurology singularity",
    "AI chatbots": "ChatGPT OpenAI ClaudeAI* ArtificialSentience* artificial* ChatGPTcomplaints* "
                   "CharacterAI LocalLLaMA",
    "fringe & conspiracy": "conspiracy conspiracytheories* GangStalking* Gangstalking* TargetedIndividuals* "
                           "AntiGangstalking* freeenergy* ElectricUniverse* HighStrangeness* Glitch_in_the_Matrix* "
                           "simulationtheory* Experiencers* aliens UFOs Paranormal* remoteviewing* "
                           "AlternativeHistory* flatearth* MandelaEffect*",
    "spiritual & occult": "spirituality* awakened* kundalini* Jung* Gnosticism* occult* Kabbalah* "
                          "astralprojection* LucidDreaming* Psychic* Synchronicity* Numerology* "
                          "Christianity Catholicism* exchristian* Buddhism* Meditation* religion*",
    "drugs": "Psychonaut* LSD* shrooms* DMT* Drugs ketamine* leaves* trees researchchemicals* "
             "benzodiazepines* ADHD adderall* methamphetamine* Stims* microdosing*",
    "life & confession": "offmychest TrueOffMyChest confession* self* CasualConversation tifu "
                         "LetsNotMeet* AskMen AskWomen AskOldPeople* relationship_advice BreakUps* Divorce* "
                         "lonely* ForeverAlone* venting* decidingtobebetter* getdisciplined*",
    "parenting & birth": "beyondthebump* BabyBumps Mommit* daddit* Parenting toddlers* NewParents* "
                         "Postpartum_Depression* TryingForABaby*",
    "creative": "writing* Poetry* ArtistLounge* WeAreTheMusicMakers* books* Screenwriting* comics* "
                "selfpublish* Filmmakers*",
    "work, money & tech": "cscareerquestions ExperiencedDevs* sysadmin* programming antiwork Entrepreneur "
                          "wallstreetbets CryptoCurrency Bitcoin* personalfinance startups* overemployed*",
    "military & medicine": "veterans* army* Military* medicine* medicalschool* Residency* nursing* "
                           "AskDocs ems* Paramedics*",
}

# a first-person disclosure in one sentence: "I was psychotic", "my manic episode", "when I heard voices"
DISCLOSURE = re.compile(
    r"\b(?:i|i'm|i've|i'd|im|ive|me|my)\b[^.!?\n]{0,70}?"
    r"(?:psychos[ie]s|psychotic|schizo\w*|manic|mania\b|delusion|hallucinat|hearing voices|heard voices|"
    r"psych ward|committed|sectioned|antipsychotic|bipolar\s*(?:1|i\b|type 1))", re.I)

POST_PAGES = 6          # most pages (100 posts each) followed per off-topic subreddit and bundle
GLOBAL_PAGES = 10       # most pages per bundle and year across all of Reddit
COMMENT_PAGES = 3
DISCLOSER_PRIO = 7.0    # writer-queue priority for a first-person discloser found outside the mental-health subs


def hunt_subs(extra: list[str] | None = None) -> list[tuple[str, str, bool]]:
    """(subreddit, group, search comments?) in priority order; `extra` subreddits join at the front."""
    out, seen = [], set()
    for s in extra or []:
        name = s.strip().strip("*")
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append((name, "your extra subreddits", True))
    for grp, subs in GROUPS.items():
        for tok in subs.split():
            name = tok.rstrip("*")
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            out.append((name, grp, tok.endswith("*")))
    return out


def query_of(bundle: str, split: bool) -> list[str]:
    phrases = BUNDLES[bundle]
    return list(phrases) if split else [" OR ".join(phrases)]


class Hunt:
    """Plans and runs the hunt's searches, one request per call to step()."""

    def __init__(self, cfg, store, api, *, extra_subs=None, skip_subs=(), seed: int = 13, log=print):
        self.cfg, self.store, self.api, self.log = cfg, store, api, log
        self.rng = random.Random(seed)
        self.skip = {s.lower() for s in skip_subs}
        self.subs = [t for t in hunt_subs(extra_subs) if t[0].lower() not in self.skip]
        self.groups = {s.lower(): g for s, g, _ in self.subs}
        self.split = store.get_state("hunt:split") == "1"
        self.global_ok = store.get_state("hunt:global") != "0"
        self.no_comments = {k.split(":", 2)[2] for (k,) in store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'hunt:nocomments:%'").fetchall()}
        self.jobs: list | None = None
        self.fails = 0
        self.global_fails = 0
        self.global_busy = 0
        self.or_fails = 0
        self.found_subs: dict = {}

    # ------------------------------------------------------------------ plan
    def _done(self, key: str) -> str | None:
        return self.store.get_state(key)

    def plan(self) -> None:
        after, before, *_ = self.cfg.date_bounds()
        before = min(before, int(time.time()))
        y0 = max(2008, dt.datetime.fromtimestamp(after, dt.timezone.utc).year)
        y1 = dt.datetime.fromtimestamp(before - 1, dt.timezone.utc).year
        jobs = []
        for qi, b in enumerate(BUNDLE_ORDER):
            for q in query_of(b, self.split):
                if self.global_ok:
                    for y in range(y1, y0 - 1, -1):
                        ys = int(dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc).timestamp())
                        ye = min(before, int(dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp()))
                        jobs.append((0 + qi * 0.3 + (y1 - y) * 0.05 + self.rng.random() * 0.2,
                                     ["", "post", b, q, max(after, ys), ye, 0]))
                for gi, (sub, grp, comments) in enumerate(self.subs):
                    base = 1 + qi * 0.25 + gi * 0.004 + self.rng.random() * 0.6
                    jobs.append((base, [sub, "post", b, q, after, before, 0]))
                    if comments and b in ("psychosis", "hindsight", "mania") and sub.lower() not in self.no_comments:
                        jobs.append((base + 1.2, [sub, "comment", b, q, after, before, 0]))
        todo = []
        for prio, j in jobs:
            st = self._done(self._key(j))
            if st == "done":
                continue
            if st:                                   # resume a half-walked search from its saved cursor
                try:
                    j[5], j[6] = int(st.split(",")[0]), int(st.split(",")[1])
                except (ValueError, IndexError):
                    pass
            todo.append((prio, j))
        todo.sort(key=lambda t: t[0])
        self.jobs = [j for _, j in todo]
        n_glob = sum(1 for j in self.jobs if not j[0])
        self.log(f"[hunt] {len(self.jobs):,} searches planned: {len(self.subs)} off-topic subreddits"
                 + (f", plus {n_glob} across all of Reddit" if n_glob else ""))

    @staticmethod
    def _key(j) -> str:
        sub, kind, b, q, after, before, pages = j
        return f"hunt:{(sub or '*').lower()}:{kind}:{b}:{zlib.crc32(q.encode()) % 10**8}:{after}"

    def available(self) -> bool:
        if self.jobs is None:
            self.plan()
        return bool(self.jobs)

    # ------------------------------------------------------------------ run
    def step(self) -> tuple[list[dict], int]:
        """One search request. Returns (inserted rows, how many came back)."""
        if not self.available():
            return [], 0
        j = self.jobs.pop(0)
        sub, kind, b, q, after, before, pages = j
        if not sub and not self.global_ok:
            return [], 0
        if kind == "comment" and sub.lower() in self.no_comments:
            return [], 0
        params = {"after": after, "before": before, "sort": "desc", "limit": 100,
                  "fields": POST_FIELDS if kind == "post" else COMMENT_FIELDS}
        if sub:
            params["subreddit"] = sub
        params["query" if kind == "post" else "body"] = q
        endpoint = "/api/posts/search" if kind == "post" else "/api/comments/search"
        try:
            data = self.api.get(endpoint, params, max_retries=1)
        except Exception as e:  # noqa: BLE001 — keyword search is fussy; learn what it refuses and move on
            self._failed(j, str(e))
            return [], 0
        self.fails = 0
        if " OR " in q:
            self.or_fails = 0
        items = data.get("data", []) if isinstance(data, dict) else (data or [])
        src = SOURCE if sub else SOURCE_GLOBAL
        rows = [r for r in (normalise(x, kind, src) for x in items) if r and not self.cfg.is_excluded_author(r["author"])]
        self.store.insert_items(rows)
        for r in rows:
            k = (r.get("subreddit") or "?").lower()
            self.found_subs[k] = self.found_subs.get(k, 0) + 1
        # walk back in time while pages come back full
        cap = GLOBAL_PAGES if not sub else POST_PAGES if kind == "post" else COMMENT_PAGES
        stamps = [int(float(x.get("created_utc") or 0)) for x in items]
        if len(items) >= 100 and pages + 1 < cap and stamps and min(stamps) > after:
            nxt = [sub, kind, b, q, after, min(stamps), pages + 1]
            self.store.set_state(self._key(j), f"{min(stamps)},{pages + 1}")
            self.jobs.insert(min(len(self.jobs), 3 + self.rng.randrange(0, 12)), nxt)
        else:
            self.store.set_state(self._key(j), "done")
        return rows, len(items)

    def _failed(self, j, err: str) -> None:
        sub, kind, b, q, after, before, pages = j
        low = err.lower()
        busy = any(t in low for t in ("timed out", "timeout", "too many", "busy", "overload", "rate"))
        if not sub:
            if busy:
                self.global_busy += 1
            else:
                self.global_fails += 1
            if self.global_fails >= 2 or self.global_busy >= 6:   # the archive won't search all of Reddit: drop it
                self.global_ok = False
                self.store.set_state("hunt:global", "0")
                self.jobs = [x for x in self.jobs if x[0]]
                self.log("  hunt: the archive doesn't allow keyword search across all of Reddit; "
                         "searching the off-topic subreddits one by one instead")
            return
        if " OR " in q and not busy and not self.split and kind == "post":
            self.or_fails += 1
        if self.or_fails >= 3 and not self.split:
            self.split = True                               # the archive keeps refusing OR: re-plan, single phrases
            self.store.set_state("hunt:split", "1")
            self.log("  hunt: the archive refused OR-searches; switching to one phrase per search")
            self.plan()
            return
        if kind == "comment" and not busy:
            self.no_comments.add(sub.lower())
            self.store.set_state(f"hunt:nocomments:{sub.lower()}", "1")
            self.jobs = [x for x in self.jobs if not (x[1] == "comment" and x[0].lower() == sub.lower())]
            return
        if busy and pages < 50:
            j[6] = pages + 25                               # retry later, at most once more
            self.jobs.append(j)
        self.fails += 1

    # ------------------------------------------------------------------ follow-up
    def disclosers(self, rows: list[dict]) -> list[str]:
        """Authors of hits that read as a first-person disclosure, posted outside the mental-health subreddits."""
        out = []
        for r in rows:
            if (r.get("subreddit") or "").lower() in self.skip:
                continue
            text = f"{r.get('title') or ''}. {r.get('body') or ''}"
            if DISCLOSURE.search(text):
                out.append(r["author"])
        return out

    def report(self, top: int = 12) -> str:
        if not self.found_subs:
            return ""
        best = sorted(self.found_subs.items(), key=lambda t: -t[1])[:top]
        return ", ".join(f"r/{s} {n:,}" for s, n in best)
