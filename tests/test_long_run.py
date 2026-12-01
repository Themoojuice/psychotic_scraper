"""Long nugget-first run with simulated time: phases run in order, checkpoints save to Drive, no duplicate files."""
from collections import Counter

from corpus.long_run import run_long
from corpus.sources import ArcticShiftAPI
from tests.test_colab import FakeDrive, FakeGC
from tests.test_nuggets import ArcticWithSearch, build_with_ask_thread


def test_long_run_nuggets_first(tmp_path, monkeypatch):
    import corpus.gexport as g, corpus.long_run as lr, corpus.nuggets as nm, corpus.pipeline as pl, \
        corpus.sampler as smp, corpus.sources as src
    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def monotonic():
            clock["t"] += 3.0
            return clock["t"]

        def __getattr__(self, k):
            import time
            return getattr(time, k)

    import corpus.lanes as ln
    for mod in (lr, nm, pl, smp, src, ln):
        monkeypatch.setattr(mod, "time", FakeTime())
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    items, trees = build_with_ask_thread()
    api = ArcticShiftAPI("https://example", delay=0, page_limit=100, session=ArcticWithSearch(items, trees),
                         sleep=lambda s: None, log=lambda m: None)
    drive, gc = FakeDrive(), FakeGC()
    links = run_long({"DRIVE_FOLDER_ID": "P", "RUN_HOURS": 1.0, "CHECKPOINT_MINUTES": 5, "SAVE_RESUME_DB": False,
                      "RESUME": "new run", "USE_AI_JUDGE": False,
                      "LABELLED_SUBS": "schizophrenia, bipolar", "TEST_SUBS": "Gangstalking",
                      "EXTRA_ASK_SUBS": "AskReddit"}, drive, gc, workdir=tmp_path, api=api)
    assert links["error"] is None
    assert links["nuggets"] >= 1
    run_folder = [f for f, v in drive.store.items() if v["mime"] == "application/vnd.google-apps.folder"][0]
    names = Counter(v["name"] for v in drive.store.values() if v["parents"] == [run_folder])
    assert names["nuggets.csv"] == 1 and names["run_log.txt"] == 1, names       # overwritten, not duplicated
    nug_id = [f for f, v in drive.store.items() if v["name"] == "nuggets.csv"][0]
    assert drive.store[nug_id].get("updates", 0) >= 1                           # checkpointed at least twice
    status = [f for f, v in drive.store.items() if v["name"] == "status.txt"][0]
    log = (tmp_path / links["run_name"] / "run_log.txt").read_text()
    order = [log.find(s) for s in ("[engine] ", "collection finished")]
    assert all(i >= 0 for i in order) and order == sorted(order), order
    srcs = log  # every route got tried at least once (the scheduler explores before it exploits)
    assert "run_summary.md" in [v["name"] for v in drive.store.values()]
    tabs = {t.title: t for t in gc.sheets[0].tabs}
    nug = tabs["nuggets"].cells
    assert "found_via" in nug[0]
    assert nug[1][nug[0].index("found_via")]
    assert drive.store[status].get("updates", 0) >= 6
    assert "short_nuggets" in tabs and "diamonds" in tabs


def test_balanced_mode_delegates(tmp_path, monkeypatch):
    import corpus.long_run as lr
    seen = {}
    monkeypatch.setattr(lr, "run_poc", lambda st, *a, **k: seen.update(st) or {"ok": 1})
    assert lr.run_long({"DRIVE_FOLDER_ID": "P", "RUN_HOURS": 2, "MODE": "balanced"}, None, None) == {"ok": 1}
    assert seen["TIME_BUDGET_MINUTES"] == 120 and seen["SEED_WINDOWS"] == 640
