"""End-to-end Colab run against a synthetic Reddit served by a fake Arctic Shift API,
with fake Google Drive and Sheets clients."""
import bisect
import re
import datetime as dt
import random
from urllib.parse import urlparse

import pytest

from corpus.colab_run import run_poc
from corpus.sampler import allocate
from corpus.sources import ArcticShiftAPI


def ts(y, m=1, d=1):
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp())


# ------------------------------------------------------------------ synthetic Reddit
def build_reddit(seed=1):
    rng = random.Random(seed)
    items = []   # dicts with kind,id,author,subreddit,created_utc,title/selftext/body
    n = 0
    disclose = {
        "schizophrenia": ["I was diagnosed with schizophrenia {y} years ago and the voices told me I was being watched.",
                          "I have schizoaffective disorder, bipolar type. When I was psychotic I believed the TV sent me messages."],
        "bipolar": ["I was diagnosed with bipolar 1 after a manic episode where I didn't sleep for days and felt invincible.",
                    "My psychiatrist diagnosed me with bipolar 2 last year."],
        "Gangstalking": ["They are following me everywhere and the signs are in the number plates."],
    }
    filler = ["Anyone else find mornings hard?", "Lithium levels came back fine.", "Thanks for sharing this.",
              "What helped you most?", "My son was diagnosed with schizophrenia and I'm lost."]
    authors = {sub: [f"{sub[:4]}_user{i}" for i in range(60)] for sub in disclose}
    for sub, first_year in (("schizophrenia", 2012), ("bipolar", 2010), ("Gangstalking", 2016)):
        for year in range(first_year, 2026):
            vol = int(40 * (1.25 ** (year - first_year)))       # growing activity
            for _ in range(vol):
                n += 1
                a = rng.choice(authors[sub])
                created = rng.randrange(ts(year), ts(year + 1))
                text = rng.choice(disclose[sub]).format(y=rng.randint(2, 9)) if rng.random() < 0.15 else rng.choice(filler)
                kind = "post" if rng.random() < 0.3 else "comment"
                it = {"kind": kind, "id": f"x{n}", "author": a, "subreddit": sub, "created_utc": created}
                if kind == "post":
                    it.update(title="Post", selftext=text)
                else:
                    it.update(body=text, link_id="t3_x", parent_id="t3_x")
                items.append(it)
                if rng.random() < 0.3:      # same author elsewhere
                    n += 1
                    items.append({"kind": "comment", "id": f"x{n}", "author": a, "subreddit": "AskReddit",
                                  "created_utc": created + 3600, "body": "Unrelated chat about cooking.",
                                  "link_id": "t3_y", "parent_id": "t3_y"})
    items.sort(key=lambda i: i["created_utc"])
    return items


class Resp:
    def __init__(self, payload, status=200):
        self.status_code, self._p, self.headers, self.text = status, payload, {}, ""

    def json(self):
        return self._p


class FakeArctic:
    def __init__(self, items):
        self.items = items
        self.headers = {}
        self.by = {}
        for it in items:
            for key in (("sub", it["kind"], it["subreddit"].lower()), ("auth", it["kind"], it["author"])):
                self.by.setdefault(key, []).append(it)
        self.ts_index = {k: [i["created_utc"] for i in v] for k, v in self.by.items()}

    def get(self, url, params=None, timeout=None):
        p, path = params or {}, urlparse(url).path
        if path.endswith("/subreddits/search"):
            sub = p["subreddit"].lower()
            posts = self.by.get(("sub", "post", sub), [])
            comments = self.by.get(("sub", "comment", sub), [])
            if not posts and not comments:
                return Resp({"data": []})
            return Resp({"data": [{"display_name": p["subreddit"], "created_utc": ts(2009),
                                   "_meta": {"num_posts": len(posts), "num_comments": len(comments),
                                             "earliest_post": posts[0]["created_utc"] if posts else None,
                                             "earliest_comment": comments[0]["created_utc"] if comments else None}}]})
        kind = "post" if "/posts/" in path else "comment"
        key = ("sub", kind, p["subreddit"].lower()) if p.get("subreddit") else ("auth", kind, p["author"])
        arr, idx = self.by.get(key, []), self.ts_index.get(key, [])
        lo = bisect.bisect_left(idx, int(p["after"]))
        hi = bisect.bisect_left(idx, int(p["before"]))
        return Resp({"data": arr[lo:min(hi, lo + int(p.get("limit", 25)))]})


# ------------------------------------------------------------------ fake Google
class Exec:
    def __init__(self, v):
        self.v = v

    def execute(self):
        return self.v


class FakeFiles:
    def __init__(self, store):
        self.store = store

    def create(self, body=None, media_body=None, fields=None, supportsAllDrives=None):
        fid = f"f{len(self.store) + 1}"
        self.store[fid] = {"name": body["name"], "parents": body.get("parents"), "mime": body.get("mimeType"),
                           "path": getattr(media_body, "_filename", None)}
        return Exec({"id": fid, "webViewLink": f"https://drive/{fid}"})

    def update(self, fileId=None, media_body=None, fields=None, supportsAllDrives=None):
        self.store[fileId]["updates"] = self.store[fileId].get("updates", 0) + 1
        return Exec({"id": fileId})


class FakeDrive:
    def __init__(self):
        self.store = {}

    def files(self):
        return FakeFiles(self.store)


class FakeWS:
    def __init__(self, title):
        self.title, self.cells = title, []

    def update_title(self, t):
        self.title = t

    def clear(self):
        self.cells = []

    def resize(self, rows=None, cols=None):
        pass

    def update(self, values=None, range_name=None, value_input_option=None):
        assert value_input_option == "RAW"
        for row in values:
            for c in row:
                assert not isinstance(c, str) or len(c) <= 50000
        self.cells.extend(values)

    def freeze(self, rows=None):
        pass


class FakeSheet:
    def __init__(self, title):
        self.title, self.sheet1, self.tabs, self.url = title, FakeWS("Sheet1"), [], "https://sheet/1"
        self.tabs.append(self.sheet1)

    def add_worksheet(self, title, rows, cols):
        assert title not in [t.title for t in self.tabs], f"duplicate tab {title}"
        ws = FakeWS(title)
        self.tabs.append(ws)
        return ws

    def worksheets(self):
        return list(self.tabs)


class FakeGC:
    def __init__(self):
        self.sheets = []

    def create(self, title, folder_id=None):
        sh = FakeSheet(title)
        sh.folder_id = folder_id
        sh.id = f"sheet{len(self.sheets) + 1}"
        self.sheets.append(sh)
        return sh

    def open_by_key(self, key):
        for sh in self.sheets:
            if sh.id == key:
                return sh
        raise KeyError(key)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    import corpus.gexport as g
    monkeypatch.setattr(g.time, "sleep", lambda s: None)


def test_allocate():
    a = allocate({"a": 1000, "b": 10, "c": 0}, 30, floor=3)
    assert sum(a.values()) == 30 and a["b"] >= 3 and a["c"] >= 3 and a["a"] > a["b"]
    assert sum(allocate({"x": 1, "y": 1}, 1, floor=3).values()) == 1


def test_colab_run_end_to_end(tmp_path):
    items = build_reddit()
    api = ArcticShiftAPI("https://example", delay=0, page_limit=100, session=FakeArctic(items),
                         sleep=lambda s: None, log=lambda m: None)
    drive, gc = FakeDrive(), FakeGC()
    links = run_poc({"DRIVE_FOLDER_ID": "PARENT", "TIME_BUDGET_MINUTES": 30, "SEED_WINDOWS": 60,
                     "MAX_USERS": 20, "MAX_ITEMS_PER_USER": 150,
                     "LABELLED_SUBS": "schizophrenia, bipolar, r/NoSuchSub", "TEST_SUBS": "Gangstalking"},
                    drive, gc, workdir=tmp_path, api=api)
    assert links["error"] is None
    # run folder created inside the user's folder; files and status uploaded into it
    run_folder = [f for f, v in drive.store.items() if v["mime"] == "application/vnd.google-apps.folder"][0]
    assert drive.store[run_folder]["parents"] == ["PARENT"]
    names = {v["name"] for v in drive.store.values() if v["parents"] == [run_folder]}
    for n in ("status.txt", "users.csv", "timeline.parquet", "quote_bank.md", "sampling_summary.csv", "run_log.txt"):
        assert n in names, n
    assert drive.store[[f for f, v in drive.store.items() if v["name"] == "status.txt"][0]]["updates"] >= 5
    sh = gc.sheets[0]
    assert sh.folder_id == run_folder
    tabs = {t.title: t for t in sh.tabs}
    for t in ("README", "sampling_summary", "volume_by_year", "users", "review_sample", "disclosures", "quote_bank"):
        assert t in tabs, t
    assert any(t.startswith("timeline") for t in tabs)
    users = tabs["users"].cells
    header = users[0]
    groups = {r[header.index("latest_group")] for r in users[1:]}
    assert {"sz_spectrum", "bipolar"} <= groups
    # no raw usernames anywhere in the sheet
    flat = " ".join(str(c) for t in sh.tabs for r in t.cells for c in r)
    assert "_user" not in flat
    # sampling covered every stream, sized roughly by archive volume
    summ = tabs["sampling_summary"].cells
    h = summ[0]
    rows = {(r[h.index("subreddit")], r[h.index("kind")]): r for r in summ[1:]}
    assert ("NoSuchSub", "post") not in rows
    assert all(int(r[h.index("windows_done")]) > 0 for r in rows.values())
    # histories reached outside the seed subs
    tl = tabs[[t for t in tabs if t.startswith("timeline")][0]].cells
    assert "AskReddit" in {r[tl[0].index("subreddit")] for r in tl[1:]}


def test_colab_run_respects_budget(tmp_path):
    items = build_reddit()
    clock = {"t": 0.0}
    import corpus.sampler as smp, corpus.pipeline as pl, corpus.sources as src, corpus.colab_run as cr

    class FakeTime:
        @staticmethod
        def monotonic():
            clock["t"] += 2.0          # every call costs 2 simulated seconds
            return clock["t"]

        def __getattr__(self, k):
            import time
            return getattr(time, k)

    ft = FakeTime()
    for mod in (smp, pl, src, cr):
        mod.time = ft
    try:
        api = ArcticShiftAPI("https://example", delay=0, page_limit=100, session=FakeArctic(items),
                             sleep=lambda s: None, log=lambda m: None)
        links = run_poc({"DRIVE_FOLDER_ID": "P", "TIME_BUDGET_MINUTES": 10, "SEED_WINDOWS": 2000,
                         "MAX_USERS": 500, "LABELLED_SUBS": "schizophrenia, bipolar", "TEST_SUBS": ""},
                        FakeDrive(), FakeGC(), workdir=tmp_path, api=api, reserve_minutes=2)
    finally:
        import time as real_time
        for mod in (smp, pl, src, cr):
            mod.time = real_time
    assert links["error"] is None
    assert clock["t"] < 10 * 60 + 400     # finished close to the 10-minute budget despite huge settings


class FlakyArctic(FakeArctic):
    """Every 7th search request returns the archive's 'slow down' error."""

    def __init__(self, items):
        super().__init__(items)
        self.n = 0

    def get(self, url, params=None, timeout=None):
        if "/search" in url and "subreddits" not in url:
            self.n += 1
            if self.n % 7 == 0:
                return Resp({"error": "Timeout. Maybe slow down a bit"})
        return super().get(url, params, timeout)


def test_colab_run_survives_archive_timeouts(tmp_path):
    items = build_reddit()
    api = ArcticShiftAPI("https://example", delay=0, page_limit=100, session=FlakyArctic(items),
                         sleep=lambda s: None, log=lambda m: None)
    drive, gc = FakeDrive(), FakeGC()
    links = run_poc({"DRIVE_FOLDER_ID": "P", "SEED_WINDOWS": 60, "MAX_USERS": 20, "MAX_ITEMS_PER_USER": 150,
                     "LABELLED_SUBS": "schizophrenia, bipolar", "TEST_SUBS": ""}, drive, gc,
                    workdir=tmp_path, api=api)
    assert links["error"] is None
    assert api.delay > 0          # pacing slowed down after the errors
    tabs = {t.title: t for t in gc.sheets[0].tabs}
    users = tabs["users"].cells
    h = users[0]
    pulled = [r for r in users[1:] if str(r[h.index("history_targeted")]).lower() == "true"]
    assert len(pulled) == 20      # every targeted user still processed
    tl = tabs[[t for t in tabs if t.startswith("timeline")][0]].cells
    assert "AskReddit" in {r[tl[0].index("subreddit")] for r in tl[1:]}


def test_errors_never_carry_usernames(tmp_path):
    class AlwaysBusy(FakeArctic):
        def get(self, url, params=None, timeout=None):
            if "author" in (params or {}):
                return Resp({"error": "Timeout. Maybe slow down a bit"})
            return super().get(url, params, timeout)
    items = build_reddit()
    api = ArcticShiftAPI("https://example", delay=0, page_limit=100, max_retries=2, session=AlwaysBusy(items),
                         sleep=lambda s: None, log=lambda m: None)
    drive, gc = FakeDrive(), FakeGC()
    run_poc({"DRIVE_FOLDER_ID": "P", "SEED_WINDOWS": 40, "MAX_USERS": 5, "LABELLED_SUBS": "schizophrenia, bipolar",
             "TEST_SUBS": ""}, drive, gc, workdir=tmp_path, api=api)
    blob = " ".join(str(c) for t in gc.sheets[0].tabs for r in t.cells for c in r)
    logs = " ".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.txt"))
    hits = re.findall(r"\b(?:schi|bipo|Gang)_user\d+", blob + " " + logs)
    assert not hits, hits[:5]
