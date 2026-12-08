"""v13: the hidden-gem hunt — keyword searches outside the mental-health subreddits, and following disclosers home."""
import csv
from types import SimpleNamespace as NS
from urllib.parse import urlparse

import duckdb

from corpus.hunt import BUNDLES, DISCLOSURE, Hunt, hunt_subs, query_of
from corpus.long_run import run_long
from corpus.sources import ArcticShiftAPI
from corpus.store import Store
from tests.conftest import ts
from tests.test_colab import FakeGC, Resp
from tests.test_nuggets import NUGGET, ArcticWithSearch
from tests.test_v7 import SnapDrive, build_snowball_world
from tests.test_v8 import SETTINGS, _clock
from tests.test_v10 import FakeAnthropic, _claude, _diamondish

PROF_HIDDEN = ("I've never mentioned this here, but in my second year as a postdoc I had a psychotic episode. "
               "I was convinced the lab's interferometer was picking up messages meant for me. ") * 3


def _phrases(q):
    return [p.strip().strip('"').lower() for p in q.split(" OR ")]


class HuntArctic(ArcticWithSearch):
    """The test archive, plus keyword search the way the real one does it (phrases joined with OR)."""

    def __init__(self, items, trees, *, global_ok=False, or_ok=True, comments_ok=True):
        super().__init__(items, trees)
        self.global_ok, self.or_ok, self.comments_ok = global_ok, or_ok, comments_ok
        self.calls = []

    def get(self, url, params=None, timeout=None):
        p, path = dict(params or {}), urlparse(url).path
        q = p.get("query") if path.endswith("/posts/search") else p.get("body")
        if q is None:
            return super().get(url, params, timeout)
        self.calls.append((p.get("subreddit"), "post" if "query" in p else "comment", q))
        if " OR " in q and not self.or_ok:
            return Resp({"error": "Invalid search syntax"})
        if not p.get("subreddit"):
            if not self.global_ok:
                return Resp({"error": "Full text search requires author or subreddit"})
            pool = [i for k, v in self.by.items() if k[0] == "sub" and k[1] == ("post" if "query" in p else "comment")
                    for i in v]
        else:
            if "body" in p and not self.comments_ok:
                return Resp({"error": "Not supported for this subreddit"})
            pool = self.by.get(("sub", "post" if "query" in p else "comment", p["subreddit"].lower()), [])
        phrases = _phrases(q)
        lo, hi = int(p.get("after") or 0), int(p.get("before") or 10**10)
        hits = [i for i in pool if lo <= i["created_utc"] < hi and any(
            ph in ((i.get("title") or "") + " " + (i.get("selftext") or i.get("body") or "")).lower() for ph in phrases)]
        hits.sort(key=lambda i: -i["created_utc"])
        return Resp({"data": hits[: int(p.get("limit", 25))]})


def _hidden_world():
    items, trees = build_snowball_world()
    items += [
        {"kind": "post", "id": "acad1", "author": "prof_hidden", "subreddit": "AskAcademia", "created_utc": ts(2022, 5),
         "title": "Did anyone else keep a psychiatric history secret through their PhD?", "selftext": PROF_HIDDEN,
         "num_comments": 3},
        {"kind": "post", "id": "phys1", "author": "prof_hidden", "subreddit": "Physics", "created_utc": ts(2023, 2),
         "title": "Notes on interferometer noise", "selftext": NUGGET, "num_comments": 1},
        {"kind": "post", "id": "acad2", "author": "someone_else", "subreddit": "AskAcademia", "created_utc": ts(2022, 6),
         "title": "Supervisor says the psychotic episode chapter is off topic",
         "selftext": "A student of mine wrote about a character's psychotic episode in a novel.", "num_comments": 0},
    ]
    items.sort(key=lambda i: i["created_utc"])
    return items, trees


def _api(session):
    return ArcticShiftAPI("https://example", delay=0, page_limit=100, session=session,
                          sleep=lambda s: None, log=lambda m: None)


def _cfg():
    return NS(date_bounds=lambda: (ts(2008, 1), ts(2026, 1), None, None), is_excluded_author=lambda a: False)


# ------------------------------------------------------------------ units
def test_disclosure_pattern_wants_first_person():
    assert DISCLOSURE.search("in my second year I had a psychotic episode")
    assert DISCLOSURE.search("I thought I was god. Turned out I was manic")
    assert DISCLOSURE.search("my bipolar 1 diagnosis came after the hospital")
    assert not DISCLOSURE.search("A student wrote about a character's psychotic episode in a novel.")
    assert not DISCLOSURE.search("Lithium batteries degrade faster in heat.")


def test_subs_and_queries():
    subs = hunt_subs(["MyNicheSub"])
    names = [s for s, _, _ in subs]
    assert names[0] == "MyNicheSub" and "AskAcademia" in names and "ArtificialSentience" in names
    assert len(names) == len({n.lower() for n in names}) >= 100
    assert dict((s, c) for s, _, c in subs)["ChatGPT"] is False          # busy: posts only
    assert len(query_of("psychosis", False)) == 1 and " OR " in query_of("psychosis", False)[0]
    assert query_of("psychosis", True) == BUNDLES["psychosis"]


def test_hunt_falls_back_and_follows_disclosers(tmp_path):
    items, trees = _hidden_world()
    fake = HuntArctic(items, trees, global_ok=False)
    store = Store(tmp_path / "db.duckdb")
    h = Hunt(_cfg(), store, _api(fake), skip_subs=["schizophrenia"], log=lambda m: None)
    assert h.available() and any(not j[0] for j in h.jobs)              # tries all of Reddit first
    rows_all = []
    for _ in range(3000):
        if not h.available():
            break
        rows, _ = h.step()
        rows_all += rows
    assert not h.global_ok and store.get_state("hunt:global") == "0"    # refused twice: dropped quietly
    assert any(r["id"] == "acad1" for r in rows_all)
    assert h.disclosers(rows_all).count("prof_hidden") >= 1
    assert "someone_else" not in h.disclosers(rows_all)                  # third person: not a discloser
    # finished searches are remembered: a fresh planner skips them
    h2 = Hunt(_cfg(), store, _api(fake), skip_subs=["schizophrenia"], log=lambda m: None)
    h2.plan()
    assert not h.jobs and len(h2.jobs) == 0


def test_hunt_splits_or_and_drops_refused_comment_search(tmp_path, monkeypatch):
    import corpus.hunt as hm
    monkeypatch.setattr(hm, "GROUPS", {"science & academia": "AskAcademia* Physics neuroscience*"})
    items, trees = _hidden_world()
    fake = HuntArctic(items, trees, or_ok=False, comments_ok=False)
    store = Store(tmp_path / "db.duckdb")
    h = Hunt(_cfg(), store, _api(fake), log=lambda m: None)
    h.global_ok = False
    h.plan()
    found = []
    for _ in range(3000):
        if not h.available():
            break
        rows, _ = h.step()
        found += rows
    assert h.split and store.get_state("hunt:split") == "1"
    assert any(r["id"] == "acad1" for r in found)                        # single phrases still find it
    assert h.no_comments                                                 # refused comment searches are dropped


def test_hunt_in_a_run_pulls_the_hidden_writers_history(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = _hidden_world()
    fake = FakeAnthropic(_diamondish)
    _claude(monkeypatch, fake)
    links = run_long({**SETTINGS, "MAX_SPEND_USD": 2.0, "HIDDEN_GEM_SHARE": 0.5, "HUNT_SUBS": "AskAcademia"},
                     SnapDrive(tmp_path / "d"), FakeGC(), workdir=tmp_path / "w",
                     api=_api(HuntArctic(items, trees)))
    assert links["error"] is None
    con = duckdb.connect(str(tmp_path / "w" / links["run_name"] / "data" / "_private" / "corpus.duckdb"),
                         read_only=True)
    src = dict(con.execute("SELECT id, source FROM items WHERE id IN ('acad1', 'phys1')").fetchall())
    con.close()
    assert src.get("acad1", "").startswith("hunt:")
    assert src.get("phys1") == "hunt:writer"                             # the long account, found via their history
    summary = (tmp_path / "w" / links["run_name"] / "data" / "exports" / "run_summary.md").read_text()
    assert "Hidden-gem hunt" in summary and "AskAcademia" in summary


def test_every_notebook_cell_compiles():
    """v13.1: a string the builder mangled into a syntax error reached Colab once. Compile every code cell."""
    import json
    from pathlib import Path
    nb = json.loads((Path(__file__).parent.parent / "notebooks" / "psychosis_corpus_colab.ipynb").read_text())
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in "".join(c["source"]).splitlines())
            compile(src, f"notebook cell {i}", "exec")
