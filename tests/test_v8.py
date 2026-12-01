"""v8: continuous two-stage judging, the learner, the self-tuning engine, auto-resume, progress Sheet."""
import random
import threading
import time
from pathlib import Path

import duckdb

from corpus.judge import Judge, JudgePool, _pick_models, parse_judgment
from corpus.learner import QualityModel, rank_corr
from corpus.long_run import pick_resume, resume_mode, run_long
from corpus.nuggets import score_text
from corpus.sources import ArcticShiftAPI
from corpus.store import Store
from tests.test_colab import FakeGC
from tests.test_nuggets import NUGGET, ArcticWithSearch
from tests.test_v7 import DIAMOND, SnapDrive, build_snowball_world


def _clock(monkeypatch, step=3.0):
    import corpus.gexport as g, corpus.judge as jm, corpus.lanes as ln, corpus.long_run as lr, corpus.nuggets as nm, \
        corpus.pipeline as pl, corpus.sampler as smp, corpus.sources as src
    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def monotonic():
            clock["t"] += step
            return clock["t"]

        def __getattr__(self, k):
            return getattr(time, k)
    for mod in (lr, nm, pl, smp, src, jm, ln):
        monkeypatch.setattr(mod, "time", FakeTime())
    monkeypatch.setattr(g.time, "sleep", lambda s: None)


def _wait(s):
    threading.Event().wait(s)        # real wall-clock wait, whatever other tests did to time.sleep


def _reply(score, stance="retrospective"):
    return ('{"score": %s, "onset": 3, "insight": 3, "phenomenology": 3, "articulacy": 3, "stance": "%s", '
            '"topics": ["voices", "prodrome"], "note": "vivid"}' % (score, stance))


def two_stage_judge(calls=None):
    calls = calls if calls is not None else {"screen": 0, "confirm": 0}

    def screen(prompt):
        calls["screen"] += 1
        return _reply(7.5 if "closest analogy" in prompt.split("ACCOUNT:", 1)[1] else 5, "mixed")

    def confirm(prompt):
        calls["confirm"] += 1
        return _reply(9.5)
    return Judge(generate=screen, model="flash", confirm_generate=confirm, confirm_model="pro", log=lambda m: None,
                 retry_sleep=0), calls


def mk_api(items, trees):
    return ArcticShiftAPI("https://example", delay=0, page_limit=100, session=ArcticWithSearch(items, trees),
                          sleep=lambda s: None, log=lambda m: None)


SETTINGS = {"DRIVE_FOLDER_ID": "P", "RUN_HOURS": 0.75, "CHECKPOINT_MINUTES": 5, "SHEET_EVERY_MINUTES": 10,
            "LABELLED_SUBS": "schizophrenia, bipolar, Psychosis", "TEST_SUBS": "", "EXTRA_ASK_SUBS": ""}


# ------------------------------------------------------------------ units
def test_parse_stance_and_model_choice():
    d = parse_judgment('{"score": 9, "onset": 3, "insight": 2, "phenomenology": 3, "articulacy": 3, '
                       '"stance": "Retrospective (looking back)", "note": "x"}')
    assert d["stance"] == "retrospective"
    assert parse_judgment('{"score": 9, "onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1}')["stance"] == ""
    assert parse_judgment("[1, 2]") is None
    assert _pick_models(["google/gemini-2.5-flash-lite", "google/gemini-2.5-flash", "google/gemini-2.5-pro"]) == \
        ("google/gemini-2.5-flash", "google/gemini-2.5-pro")
    assert _pick_models(["google/gemini-2.5-flash"]) == ("google/gemini-2.5-flash", None)
    assert _pick_models([]) == (None, None)


def test_judge_pauses_instead_of_dying():
    j = Judge(generate=lambda p: "nonsense", model="m", log=lambda m: None, pause_seconds=0.2, retry_sleep=0)
    for _ in range(6):
        assert j.rate("x") is None
    assert j.enabled and not j.available() and j.pauses == 1       # paused, not switched off
    _wait(0.25)
    assert j.available()


def test_store_migrates_v7_judgments(tmp_path):
    db = tmp_path / "v7.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE judgments (kind VARCHAR, id VARCHAR, score DOUBLE, onset DOUBLE, insight DOUBLE, "
                "phenomenology DOUBLE, articulacy DOUBLE, note VARCHAR, model VARCHAR, "
                "judged_at TIMESTAMP DEFAULT current_timestamp, PRIMARY KEY (kind, id))")
    con.execute("INSERT INTO judgments (kind, id, score) VALUES ('post', 'a', 9)")
    con.close()
    s = Store(db)
    cols = [r[0] for r in s.con.execute("DESCRIBE judgments").fetchall()]
    assert {"stance", "stage", "screen_score", "topics"} <= set(cols)
    assert s.con.execute("SELECT score FROM judgments").fetchall() == [(9.0,)]
    s.close()


def test_learner_beats_the_rule_based_score():
    rng = random.Random(3)
    ds, ys = [], []
    for k in range(160):
        good = k % 4 == 0
        # identical cue-heavy text for both; only the wording that Gemini loves differs
        text = (NUGGET + (" Everything became a shimmering cathedral of quiet portents." if good else
                          " Anyway that's my two cents, hope it helps.")) + f" #{k}"
        d = score_text(text)
        d.update(text=text, kind="comment", id=str(k))
        ds.append(d)
        ys.append(9.0 + rng.random() if good else 4.0 + rng.random())
    m = QualityModel(log=lambda s: None)
    assert m.fit(ds, ys)
    if not m._sk:                      # without scikit-learn it learns from the cue counts only
        assert len(m.predict(ds[:3])) == 3 and m.kind == "cues only"
        return
    best = rank_corr([d["text"].count("portents") for d in ds], ys)     # the most any ranking can reach here
    assert m.cv_corr is not None and m.cv_corr > 0.85 * best
    assert m.heur_corr is None or m.cv_corr > m.heur_corr + 0.3
    p = m.predict([ds[0], ds[1]])
    assert p[0] > p[1] + 2
    assert rank_corr([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]) > 0.99


def test_pool_threads_and_falls_back():
    j = Judge(generate=lambda p: _reply(8), model="m", log=lambda m: None, retry_sleep=0)
    pool = JudgePool(j, workers=2, log=lambda m: None)
    for k in range(6):
        pool.submit({"kind": "post", "id": str(k), "judge_text": "x"})
    got = pool.wait(5)
    assert len(got) == 6 and all(r["score"] == 8 for _, _, r in got) and pool.threaded

    # a judge that only works on the main thread: the pool notices and switches to synchronous mode
    def main_only(p):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("must run on the main thread")
        return _reply(7)
    j2 = Judge(generate=main_only, model="m", log=lambda m: None, retry_sleep=0)
    pool2 = JudgePool(j2, workers=2, log=lambda m: None)
    for k in range(3):
        pool2.submit({"kind": "post", "id": str(k), "judge_text": "x"})
    deadline = time.time() + 5
    while pool2.threaded and time.time() < deadline:
        pool2.poll()
        _wait(0.02)
    assert not pool2.threaded and j2.rate("x")["score"] == 7

    # a judge that hangs: after the stall timeout the pool hands queued work back
    gate = threading.Event()
    j3 = Judge(generate=lambda p: (gate.wait(10), _reply(6))[1], model="m", log=lambda m: None, retry_sleep=0)
    pool3 = JudgePool(j3, workers=1, log=lambda m: None, stall_seconds=0.3)
    for k in range(3):
        pool3.submit({"kind": "post", "id": str(k), "judge_text": "x"})
    _wait(0.4)
    back = pool3.poll()
    gate.set()
    assert not pool3.threaded and len(back) == 2 and all(r is None for _, _, r in back)


def test_api_pacing_recovers():
    api = ArcticShiftAPI("https://example", delay=1.0, session=None, sleep=lambda s: None, log=lambda m: None)
    api.delay = 4.0
    api._ok_streak = 0

    class R:
        status_code = 200
        headers = {}

        @staticmethod
        def json():
            return {"data": []}

    class S:
        headers = {}

        def get(self, *a, **k):
            return R()
    api.session = S()
    for _ in range(45):
        api.get("/api/posts/search", {"subreddit": "x"})
    assert 2.0 <= api.delay < 4.0           # eases back gradually...
    for _ in range(60):
        api.get("/api/posts/search", {"subreddit": "x"})
    assert api.delay == 1.0                 # ...to the normal pace


# ------------------------------------------------------------------ end to end
def test_v8_end_to_end_two_stage_threaded(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = build_snowball_world()
    judge, calls = two_stage_judge()
    drive, gc = SnapDrive(tmp_path / "drive"), FakeGC()
    links = run_long({**SETTINGS, "JUDGE_WORKERS": 2}, drive, gc, workdir=tmp_path / "w", api=mk_api(items, trees),
                     judge=judge)
    assert links["error"] is None and not links["resumed"]
    assert links["diamonds"] >= 5 and calls["confirm"] >= 5
    assert len(gc.sheets) == 1                      # the live progress Sheet becomes the final Sheet
    tabs = {t.title: t for t in gc.sheets[0].tabs}
    assert [t.title for t in gc.sheets[0].tabs].count("diamonds") == 1
    dia = tabs["diamonds"].cells
    h = dia[0]
    top = dia[1]
    assert top[h.index("tier")] == "diamond" and top[h.index("judged_by")] == "pro"
    assert top[h.index("stance")] == "retrospective" and top[h.index("topics")] == "voices,prodrome"
    assert "keyword_topics" in h and "topics" in tabs                 # every account tagged; topic tally tab
    assert tabs["topics"].cells[1][0] == "(all)" and len(tabs["topics"].cells) == 20
    assert "THIS SESSION" in " ".join(r[0] for r in tabs["README"].cells if r)
    run = tmp_path / "w" / links["run_name"]
    db = run / "data" / "_private" / "corpus.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    stages = dict(con.execute("SELECT stage, count(*) FROM judgments GROUP BY 1").fetchall())
    hidden = con.execute("SELECT count(*) FROM judgments j JOIN items i USING (kind, id) "
                         "WHERE i.author LIKE 'newwriter_%' AND j.score >= 9").fetchall()[0][0]
    con.close()
    assert stages.get("confirm", 0) >= 5 and stages.get("screen", 0) >= 5
    assert hidden >= 3                  # diamonds reachable only through a reply thread under another diamond
    summary = (run / "data" / "exports" / "run_summary.md").read_text()
    assert "## Routes" in summary and "ask-threads" in summary and "Diamonds (9+) by stance" in summary
    status = [v for v in drive.store.values() if v["name"] == "status.txt"][0]
    st = Path(status["snap"]).read_text()
    assert "live Sheet" in st and "best route now" in st and "DONE" in st
    names = [v["name"] for v in drive.store.values()]
    assert names.count("run_summary.md") == 1 and names.count("diamonds.csv") == 1
    assert names.count("browser_manifest.json") == 1 and "browser_01.json" in names     # data for the reader page
    import json as _j
    man = _j.loads((run / "data" / "exports" / "browser_manifest.json").read_text())
    assert man["counts"]["diamond"] >= 5 and man["counts"]["total"] >= man["counts"]["judged"]


def test_auto_resume_continues_unfinished_but_not_finished(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = build_snowball_world()
    drive = SnapDrive(tmp_path / "drive")
    judge, _ = two_stage_judge()
    l1 = run_long({**SETTINGS, "RUN_HOURS": 0.5}, drive, FakeGC(), workdir=tmp_path / "w1",
                  api=mk_api(items, trees), judge=judge)
    # finished runs are not resumed by "auto"...
    assert resume_mode("auto") == "auto" and resume_mode(True) == "resume latest" and resume_mode(False) == "new run"
    assert pick_resume(drive, "P", "auto") is None
    assert pick_resume(drive, "P", "resume latest")["folder_name"] == l1["run_name"]
    # ...but a run whose session died after a save is
    status = [v for v in drive.store.values() if v["name"] == "status.txt"][0]
    p = Path(status["snap"])
    p.write_text("\n".join(ln for ln in p.read_text().splitlines() if "DONE (" not in ln) + "\n")
    r = pick_resume(drive, "P", "auto")
    assert r and r["folder_name"] == l1["run_name"] and r["last_save_n"] >= 1 and "items" in r["last_save"]
    judge2, _ = two_stage_judge()
    gc2 = FakeGC()
    l2 = run_long({**SETTINGS, "RUN_HOURS": 0.5}, drive, gc2, workdir=tmp_path / "w2", api=mk_api(items, trees),
                  judge=judge2)
    assert l2["resumed"] and l2["run_name"] == l1["run_name"] and l2["judged"] >= l1["judged"]
    folders = [v for v in drive.store.values() if v["mime"] == "application/vnd.google-apps.folder"
               and v["name"].startswith("longrun_")]
    assert len(folders) == 1
    st = p.read_text()
    assert "Resumed" in st and f"save {r['last_save_n'] + 1}:" in st
    # pseudonyms are stable across sessions (the hashing key is kept in the private database)
    import csv
    def pseudo_ids(w):
        f = tmp_path / w / l1["run_name"] / "data" / "exports" / "users.csv"
        return {row["pseudo_id"] for row in csv.DictReader(open(f))}
    assert pseudo_ids("w1") & pseudo_ids("w2")


def test_no_judge_still_runs(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = build_snowball_world()
    off = Judge(generate=None, log=lambda m: None)
    off.enabled = False
    gc = FakeGC()
    links = run_long({**SETTINGS, "RUN_HOURS": 0.5, "SAVE_RESUME_DB": False}, SnapDrive(tmp_path / "d"), gc,
                     workdir=tmp_path, api=mk_api(items, trees), judge=off)
    assert links["error"] is None
    dia = {t.title: t for t in gc.sheets[0].tabs}["diamonds"].cells
    assert len(dia) > 1 and dia[1][dia[0].index("tier")].startswith("diamond (unjudged")


def test_learner_v96_parts_and_fallback():
    """v9.6: sub-scores and unjudged texts feed the model; it still works without scikit-learn."""
    rng = random.Random(5)
    ds, ys, subs = [], [], []
    for k in range(120):
        good = k % 3 == 0
        text = (NUGGET + (" It crept in slowly: the radio began to speak to me in particular." if good else
                          " Anyway that's my two cents, hope it helps.")) + f" #{k}"
        d = score_text(text)
        d.update(text=text, kind="post", id=str(k))
        ds.append(d)
        ys.append(9.0 + rng.random() if good else 3.0 + 2 * rng.random())
        subs.append([3, 3, 2, 2] if good else [1, 1, 1, 1])
    pool = [NUGGET + f" unjudged {k} the radio spoke" for k in range(200)]
    m = QualityModel(log=lambda s: None)
    assert m.fit(ds, ys, subs=subs, unlabelled=pool)
    p = m.predict(ds[:6])
    assert all(1.0 <= v <= 10.0 for v in p) and p[0] > p[1] + 2
    if m._sk:
        assert m.parts == ["text", "parts", "cues"] and "sub-scores" in m.kind
        assert m.top20 is not None and m.top20 > 0.59 and "top fifth" in m.summary()   # 24 slots for 40 nines
    m2 = QualityModel(log=lambda s: None)
    m2._sk = False                                   # as if scikit-learn were missing
    assert m2.fit(ds, ys) and m2.kind == "cues only" and len(m2.predict(ds[:3])) == 3
    assert QualityModel(log=lambda s: None).fit(ds[:10], ys[:10]) is False     # too few labels
