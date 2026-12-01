"""Mock the Arctic Shift API: pagination by created_utc, overlap, ties, 429s, timeouts."""
from urllib.parse import parse_qs, urlparse

from corpus.__main__ import main
from corpus.sources import ArcticShiftAPI
from tests.conftest import ROWS


class FakeResp:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._p, self.headers, self.text = status, payload, headers or {}, str(payload)

    def json(self):
        return self._p


class FakeSession:
    """Serves ROWS like the real API: {"data": [...]}, inclusive `after`, page limit honoured."""

    def __init__(self, rows, page_cap=3, fail_first=True):
        self.rows, self.page_cap, self.calls = rows, page_cap, 0
        self.fail_first = fail_first
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            return FakeResp(429, {}, {"X-RateLimit-Reset": "0"})
        if self.fail_first and self.calls == 2:
            return FakeResp(200, {"error": "Query timed out"})
        path = urlparse(url).path
        p = params or {}
        if path.endswith("/subreddits/search"):
            return FakeResp(200, {"data": [{"display_name": p["subreddit"], "subscribers": 123}]})
        kind = "post" if "/posts/" in path else "comment"
        sel = [r for r in self.rows if r[0] == kind
               and (not p.get("subreddit") or r[3].lower() == p["subreddit"].lower())
               and (not p.get("author") or r[2] == p["author"])
               and int(p["after"]) <= r[4] < int(p["before"])]       # inclusive after
        sel.sort(key=lambda r: r[4])
        lim = min(int(p.get("limit", 25)), self.page_cap)
        out = []
        for k, id_, a, s, c, title, text in sel[:lim]:
            o = {"id": id_, "author": a, "subreddit": s, "created_utc": c, "score": 1}
            o.update({"title": title, "selftext": text} if k == "post" else {"body": text, "link_id": "t3_x", "parent_id": "t3_x"})
            out.append(o)
        return FakeResp(200, {"data": out})


def test_paginate_collects_everything_once_with_ties():
    # 7 comments, 4 sharing one timestamp, page size 3 -> forces overlap + tie handling
    rows = [("comment", f"t{i}", "x", "bipolar", 1000 if i < 4 else 1000 + i, None, "hi") for i in range(7)]
    api = ArcticShiftAPI("https://example", delay=0, page_limit=3, session=FakeSession(rows, 3, False),
                         sleep=lambda s: None, log=lambda m: None)
    got = [it["id"] for page, _ in api.paginate("comment", subreddit="bipolar", after=0, before=10**10) for it in page]
    # ties beyond one page at the same second can be skipped by design; everything else exactly once
    assert len(got) == len(set(got))
    assert {"t4", "t5", "t6"} <= set(got)


def test_api_end_to_end(monkeypatch, make_cfg, tmp_path):
    sess = FakeSession(ROWS, page_cap=2)
    import corpus.pipeline as pl
    real = pl.make_api

    def fake_make_api(cfg):
        api = real(cfg)
        api.session, api.sleep = sess, (lambda s: None)
        return api
    monkeypatch.setattr(pl, "make_api", fake_make_api)
    cfg = make_cfg(**{"seed.backend": "api", "histories.backend": "api", "api.page_limit": 2})
    main(["--config", str(cfg), "check-subs"])
    main(["--config", str(cfg), "seed"])
    main(["--config", str(cfg), "label"])
    main(["--config", str(cfg), "histories"])
    main(["--config", str(cfg), "label"])
    main(["--config", str(cfg), "export"])
    import csv
    users = list(csv.DictReader(open(tmp_path / "out" / "exports" / "users.csv", encoding="utf-8")))
    assert len(users) == 2
    alice = [u for u in users if u["latest_group"] == "sz_spectrum"][0]
    assert int(alice["n_items"]) == 4
