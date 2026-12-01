"""v7 helpers (fake Drive with snapshots, snowball world, fake judge) reused by the v8 tests."""
import shutil
from pathlib import Path

import duckdb

from corpus.judge import Judge, parse_judgment
from corpus.long_run import run_long
from corpus.nuggets import score_text
from corpus.sources import ArcticShiftAPI
from tests.test_colab import Exec, FakeDrive, FakeFiles, FakeGC, ts
from tests.test_nuggets import NUGGET, ArcticWithSearch, build_with_ask_thread

DIAMOND = ("I want to describe how it started, because it was so subtle. In the months before, everything felt slightly "
           "significant. Songs on the radio seemed meant for me. At first I thought I was just tired; I wasn't sleeping. "
           "Looking back, my brain was assigning meaning to everything. It felt like the world had a hidden layer. At "
           "the time I genuinely believed my neighbours were sending signals. The closest analogy I have is a dream you "
           "can't wake from. Insight came back slowly over months. I'm two years stable now. ") * 4
# reachable only through the reply thread: avoids the phrases the hindsight search looks for
HIDDEN = DIAMOND.replace("Looking back", "In retrospect").replace("At the time I", "Back then I")


# ------------------------------------------------------------------ fakes with list/download
class SnapFiles(FakeFiles):
    def __init__(self, store, snapdir):
        super().__init__(store)
        self.snapdir = snapdir

    def _snap(self, fid, media):
        p = getattr(media, "_filename", None)
        if p:
            dst = self.snapdir / fid
            shutil.copyfile(p, dst)
            self.store[fid]["snap"] = dst

    def create(self, body=None, media_body=None, fields=None, supportsAllDrives=None):
        r = super().create(body, media_body, fields, supportsAllDrives)
        self._snap(r.v["id"], media_body)
        return r

    def update(self, fileId=None, media_body=None, fields=None, supportsAllDrives=None):
        r = super().update(fileId, media_body, fields, supportsAllDrives)
        self._snap(fileId, media_body)
        return r

    def list(self, q="", orderBy=None, pageSize=None, fields=None, supportsAllDrives=None,
             includeItemsFromAllDrives=None):
        import re
        parent = re.search(r"'([^']+)' in parents", q).group(1)
        name = re.search(r"name contains '([^']+)'", q)
        folders = "mimeType = 'application/vnd.google-apps.folder'" in q
        out = []
        for fid, v in reversed(list(self.store.items())):
            if v["parents"] != [parent]:
                continue
            if name and name.group(1) not in v["name"]:
                continue
            if folders and v["mime"] != "application/vnd.google-apps.folder":
                continue
            out.append({"id": fid, "name": v["name"], "webViewLink": f"https://drive/{fid}"})
        return Exec({"files": out})


class SnapDrive(FakeDrive):
    def __init__(self, snapdir):
        super().__init__()
        self.snapdir = Path(snapdir)
        self.snapdir.mkdir(parents=True, exist_ok=True)

    def files(self):
        return SnapFiles(self.store, self.snapdir)

    def download_to(self, file_id, dest):
        shutil.copyfile(self.store[file_id]["snap"], dest)


def fake_judge():
    def gen(prompt):
        acct = prompt.split("ACCOUNT:", 1)[1]
        if "closest analogy" in acct:
            return '{"score": 9.5, "onset": 3, "insight": 3, "phenomenology": 3, "articulacy": 3, "note": "subtle onset"}'
        return 'Sure! {"score": 6, "onset": 1, "insight": 1, "phenomenology": 2, "articulacy": 2, "note": "solid"}'
    return Judge(generate=gen, model="fake-gemini", log=lambda m: None)


def build_snowball_world():
    items, trees = build_with_ask_thread()
    extra = []
    # recovered_1 (an ask-thread replier) has a diamond post whose replies come from new writers...
    extra.append({"kind": "post", "id": "dpost", "author": "recovered_1", "subreddit": "Psychosis",
                  "created_utc": ts(2022, 5), "title": "How it started for me", "selftext": DIAMOND, "num_comments": 5})
    trees["t3_dpost"] = [{"kind": "t1", "data": {"id": f"nw{k}", "author": f"newwriter_{k}", "subreddit": "Psychosis",
                                                  "created_utc": ts(2022, 5, 3), "link_id": "t3_dpost",
                                                  "parent_id": "t3_dpost", "body": f"Same for me {k}. " + NUGGET,
                                                  "replies": ""}} for k in range(5)]
    # ...and each new writer has a history with another strong account
    for k in range(5):
        extra.append({"kind": "post", "id": f"nwp{k}", "author": f"newwriter_{k}", "subreddit": "schizophrenia",
                      "created_utc": ts(2023, 1, 1 + k), "title": f"My story {k}", "selftext": f"Part {k}. " + HIDDEN,
                      "num_comments": 0})
    items.extend(extra)
    items.sort(key=lambda i: i["created_utc"])
    return items, trees


def _clock(monkeypatch, step=3.0):
    import corpus.gexport as g, corpus.judge as jm, corpus.lanes as ln, corpus.long_run as lr, corpus.nuggets as nm, \
        corpus.pipeline as pl, corpus.sampler as smp, corpus.snowball as sb, corpus.sources as src
    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def monotonic():
            clock["t"] += step
            return clock["t"]

        def __getattr__(self, k):
            import time
            return getattr(time, k)
    for mod in (lr, nm, pl, smp, src, sb, jm, ln):
        monkeypatch.setattr(mod, "time", FakeTime())
    monkeypatch.setattr(g.time, "sleep", lambda s: None)


def test_diamond_prescore_and_parse():
    d, n = score_text(DIAMOND), score_text(NUGGET)
    assert d["label"] == "nugget" and len(d["onset"]) >= 3 and len(d["insight"]) >= 3
    assert d["diamond_pre"] > n["diamond_pre"]
    assert parse_judgment('ok {"score": 9, "onset": 3, "insight": 2, "phenomenology": 3, "articulacy": 3, "note": "x"}')["score"] == 9
    assert parse_judgment("no json here") is None and parse_judgment('{"score": 42}') is None

# (v7's end-to-end run tests are superseded by tests/test_v8.py, which runs the v8 engine.)
