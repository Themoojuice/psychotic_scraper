import bisect
import csv
from urllib.parse import urlparse

from corpus.colab_run import run_poc
from corpus.nuggets import flatten_tree, score_text
from corpus.sources import ArcticShiftAPI
from tests.test_colab import FakeArctic, FakeDrive, FakeGC, Resp, build_reddit, ts

NUGGET = ("Looking back, I genuinely believed the TV presenters were sending me coded messages and that I'd been "
          "chosen for a mission. At the time I was convinced my neighbours could hear my thoughts. It felt completely "
          "real, more real than anything. I didn't realise I was unwell until the hospital. It's hard to describe "
          "from the inside: everything connected, every coincidence had meaning, and the fear was constant. I'm three "
          "years stable now, back at work, and I can see none of it was real, but I remember how sure I was. " * 2)
GOLD_DUST = ("They are watching me through the walls again and nobody believes me. I know the government is behind it. "
             "There is a chip in my head and they can read my thoughts. Please help me, they keep following me to work "
             "and the signs are everywhere on the number plates telling me what to do next.")
NEUTRAL = "Does anyone know if 5mg of aripiprazole makes you tired? My prescription refill is late and insurance is a mess."
CARER = ("My son has schizophrenia and he keeps saying the neighbours are watching him. Looking back I should have seen "
         "it earlier. I don't know how to help him and I'm exhausted.")


def test_nugget_scores_highest():
    n, g, q, c = (score_text(t) for t in (NUGGET, GOLD_DUST, NEUTRAL, CARER))
    assert n["label"] == "nugget" and len(n["hindsight"]) >= 4 and n["recovery"]
    assert g["label"] == "gold dust"
    assert q["label"] == "" and c["label"] != "nugget"
    assert n["score"] > g["score"] > q["score"]
    assert n["score"] > c["score"]


def test_votes_only_nudge():
    low, high = score_text(NUGGET, 0.0), score_text(NUGGET, 1.0)
    assert 0 < high["score"] - low["score"] <= 0.5


def test_flatten_tree_formats():
    nested = {"data": [{"kind": "t1", "data": {"id": "a", "body": "top", "replies": [
        {"kind": "t1", "data": {"id": "b", "body": "child", "replies": ""}},
        {"kind": "more", "data": {"children": ["x"]}}]}}]}
    reddit_style = [{"kind": "t1", "data": {"id": "a", "body": "top", "replies": {"kind": "Listing", "data": {
        "children": [{"kind": "t1", "data": {"id": "b", "body": "child", "replies": ""}}]}}}}]
    flat_list = [{"id": "a", "body": "top"}, {"id": "b", "body": "child"}]
    for tree in (nested, reddit_style, flat_list):
        out = []
        flatten_tree(tree.get("data") if isinstance(tree, dict) else tree, out)
        assert [c["id"] for c in out] == ["a", "b"]


# ------------------------------------------------------------------ end to end with an ask-thread
class ArcticWithSearch(FakeArctic):
    def __init__(self, items, trees):
        super().__init__(items)
        self.trees = trees

    def get(self, url, params=None, timeout=None):
        p, path = dict(params or {}), urlparse(url).path
        if path.endswith("/comments/tree"):
            return Resp({"data": self.trees.get(p["link_id"], [])})
        if ("title" in p or "query" in p) and path.endswith("/posts/search"):
            words = (p.get("title") or p.get("query")).strip('"').lower().split()
            field = "title" if "title" in p else None
            hits = [i for i in self.by.get(("sub", "post", p["subreddit"].lower()), [])
                    if all(w in ((i.get("title") or "") + " " + ("" if field else i.get("selftext") or "")).lower()
                           for w in words)]
            return Resp({"data": hits[: int(p.get("limit", 25))]})
        p.setdefault("after", 0)
        p.setdefault("before", 10**10)
        return super().get(url, p, timeout)


def build_with_ask_thread():
    items = build_reddit()
    ask = {"kind": "post", "id": "ask1", "author": "asker_1", "subreddit": "schizophrenia",
           "created_utc": ts(2021, 3), "title": "Those who've recovered: what did your psychosis feel like?",
           "selftext": "Curious how people describe it from the inside.", "num_comments": 40}
    items.append(ask)
    items.sort(key=lambda i: i["created_utc"])
    replies = []
    for k in range(30):
        replies.append({"kind": "t1", "data": {"id": f"r{k}", "author": f"recovered_{k}", "subreddit": "schizophrenia",
                                                "created_utc": ts(2021, 3, 2), "link_id": "t3_ask1",
                                                "parent_id": "t3_ask1",
                                                "body": (f"Reply {k}. " + NUGGET) if k % 3 else (f"Day {k}. " + GOLD_DUST),
                                                "replies": ""}})
    return items, {"t3_ask1": replies}


def test_harvest_finds_nuggets_end_to_end(tmp_path, monkeypatch):
    items, trees = build_with_ask_thread()
    api = ArcticShiftAPI("https://example", delay=0, page_limit=100, session=ArcticWithSearch(items, trees),
                         sleep=lambda s: None, log=lambda m: None)
    drive, gc = FakeDrive(), FakeGC()
    import corpus.gexport as g
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    links = run_poc({"DRIVE_FOLDER_ID": "P", "SEED_WINDOWS": 40, "MAX_USERS": 5, "NUGGET_THREADS": 10,
                     "LABELLED_SUBS": "schizophrenia, bipolar", "TEST_SUBS": ""}, drive, gc,
                    workdir=tmp_path, api=api)
    assert links["error"] is None
    tabs = {t.title: t for t in gc.sheets[0].tabs}
    assert list(tabs)[:5] == ["README", "diamonds", "nuggets", "short_nuggets", "gold_dust"]
    nug = tabs["nuggets"].cells
    h = nug[0]
    top = nug[1]
    assert top[h.index("label")] == "nugget" and "Looking back" in top[h.index("text")]
    assert sum(1 for r in nug[1:] if r[h.index("label")] == "nugget") >= 10
    dust = tabs["gold_dust"].cells
    assert len(dust) > 1 and "watching me" in dust[1][dust[0].index("text")]
    blob = " ".join(str(c) for t in gc.sheets[0].tabs for r in t.cells for c in r)
    assert "recovered_" not in blob and "asker_1" not in blob       # pseudonymised


def test_carer_filter_spares_first_person_stories():
    story = ("Looking back, I genuinely believed the nurses were actors. My mother was talking with the staff while "
             "I looked around the ward. At the time I was convinced I had a mission. I still remember arriving. " * 3)
    s = score_text(story)
    assert not s["carer"] and s["label"] == "nugget"
    assert score_text(CARER)["carer"]


def test_dedupe_keeps_best_copy():
    from corpus.nuggets import dedupe
    a = {"text": "My medication caused psychosis. This is my story. " * 20, "score": 5}
    b = {"text": "My medication caused psychosis!! This is my story... " * 20 + " edit: typo", "score": 4}
    c = {"text": "A different account entirely. " * 20, "score": 3}
    assert [d["score"] for d in dedupe([a, b, c])] == [5, 3]
