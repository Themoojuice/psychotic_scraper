"""v12: free grading (the learner stands in for the language model), the hybrid share, and the learner upgrade."""
import csv
import random
from pathlib import Path

import duckdb

from corpus.learner import QualityModel
from corpus.long_run import run_long
from tests.test_colab import FakeGC
from tests.test_v7 import SnapDrive, build_snowball_world
from tests.test_v8 import SETTINGS, _clock, mk_api
from tests.test_v10 import FakeAnthropic, _claude, _diamondish

GOOD = ("ward sectioned police voices convinced looking back hindsight my family told me what i said "
        "full blown psychotic involuntary hospital the doctors said i was catatonic").split()
FILLER = ("today work coffee anxious little worried friend movie weekend sleep tired maybe think kind of "
          "like stuff things maybe okay").split()


def _synthetic(n=520, seed=3):
    rng = random.Random(seed)
    ds, ys, sev = [], [], []
    for _ in range(n):
        g = rng.random()
        words = [rng.choice(GOOD) if rng.random() < g else rng.choice(FILLER) for _ in range(rng.randint(120, 260))]
        t = " ".join(words)
        ds.append({"text": t, "kind": "post", "words": len(words), "diamond_pre": 4 * g + rng.random()})
        ys.append(round(min(10, max(1, 1 + 9 * g + rng.gauss(0, 0.8))), 1))
        sev.append(None if rng.random() < 0.1 else min(3, max(0, round(3 * g + rng.gauss(0, 0.4)))))
    return ds, ys, sev


def _rank(a, b):
    import numpy as np
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def test_learner_adds_character_and_severity_parts_and_equates():
    ds, ys, sev = _synthetic()
    tr, te = slice(0, 420), slice(420, None)
    m = QualityModel(log=lambda *a: None)
    assert m.fit(ds[tr], ys[tr], sev=sev[tr])
    assert {"text", "chars", "sev"} <= set(m.parts)
    assert abs(sum(m._w[n] for n in m.parts) - 1) < 1e-6 and all(v >= 0 for v in m._w.values())
    raw, eq = m.predict(ds[te]), m.predict_grade(ds[te])
    assert _rank(raw, eq) > 0.999                         # equating never changes the order
    assert _rank(eq, ys[te]) > 0.7
    # equated predictions use the judge's whole range; raw regression is squeezed towards the middle
    assert max(eq) - min(eq) >= max(raw) - min(raw) - 1e-6
    sv = m.predict_severity(ds[te])
    assert sv is not None and all(0 <= v <= 3 for v in sv)
    assert _rank(sv, [s if s is not None else 1.5 for s in sev[te]]) > 0.5
    assert "severity predicted at" in m.summary()


def test_learner_small_runs_keep_the_old_parts():
    ds, ys, _ = _synthetic(n=120)
    m = QualityModel(log=lambda *a: None)
    assert m.fit(ds, ys)                                   # no severity given, too few for character n-grams
    assert "chars" not in m.parts and "sev" not in m.parts and m.predict_severity(ds) is None
    assert len(m.predict_grade(ds[:5])) == 5


def _db(tmp_path, links, sub):
    return duckdb.connect(str(tmp_path / sub / links["run_name"] / "data" / "_private" / "corpus.duckdb"),
                          read_only=True)


def _small_world_learner(monkeypatch):
    """The test world yields a few dozen grades; let the learner train on that few."""
    import corpus.lanes as ln
    import corpus.learner as lm
    monkeypatch.setattr(lm, "MIN_LABELS", 15)
    monkeypatch.setattr(ln, "MIN_LABELS", 15)


def test_free_grading_calls_no_model_and_marks_predictions(tmp_path, monkeypatch):
    _clock(monkeypatch)
    _small_world_learner(monkeypatch)
    items, trees = build_snowball_world()
    drive = SnapDrive(tmp_path / "drive")
    paid = FakeAnthropic(_diamondish)
    _claude(monkeypatch, paid)
    l1 = run_long({**SETTINGS, "RUN_HOURS": 0.5, "MAX_SPEND_USD": 2.0}, drive, FakeGC(), workdir=tmp_path / "w1",
                  api=mk_api(items, trees))
    con = _db(tmp_path, l1, "w1")
    n1 = con.execute("SELECT count(*) FROM judgments").fetchall()[0][0]
    con.close()
    assert l1["error"] is None and n1 >= 20
    # session 2: free. A new fake would record any call; there must be none
    free = FakeAnthropic(_diamondish)
    _claude(monkeypatch, free)
    # forget some grades in the saved database, so there are ungraded strong nuggets to predict (the small test
    # world runs out of new ones fast)
    snap = [v["snap"] for v in drive.store.values() if v["name"] == "corpus.duckdb"][-1]
    con = duckdb.connect(str(snap))
    con.execute("DELETE FROM judgments WHERE id IN (SELECT id FROM judgments ORDER BY id LIMIT 10)")
    con.close()
    w2 = tmp_path / "w2"
    l2 = run_long({**SETTINGS, "RUN_HOURS": 0.5, "RESUME": "resume latest", "GRADER": "free (learned)"}, drive,
                  FakeGC(), workdir=w2, api=mk_api(items, trees))
    assert l2["resumed"] and l2["error"] is None
    assert not free.calls and not free.batch_reqs
    rows = list(csv.DictReader(open(w2 / l2["run_name"] / "data" / "exports" / "diamonds.csv", encoding="utf-8")))
    pred = [r for r in rows if r["tier"].startswith("predicted")]
    assert pred, "ungraded strong nuggets should come back as predicted rows"
    assert all(r["judge_score"] == "" and r["predicted_grade"] for r in pred)
    assert all(1 <= float(r["predicted_grade"]) <= 10 for r in pred)
    graded = [r for r in rows if not r["tier"].startswith("predicted")]
    assert graded and all(r["predicted_grade"] == "" for r in graded)
    st = Path([v for v in drive.store.values() if v["name"] == "status.txt"][0]["snap"]).read_text()
    assert "Free grading" in st and "DONE" in st


def test_hybrid_floor_lets_only_the_top_share_through():
    from collections import deque
    from types import SimpleNamespace as NS
    from corpus.lanes import PQ, Engine
    eng = Engine.__new__(Engine)
    eng.grade_share, eng.model, eng._judged_preds = 0.3, NS(trained=True), [5.0] * 50
    eng.cands = {("post", str(i)): {"kind": "post", "id": str(i), "pred": 2 + i / 10, "diamond_pre": 0}
                 for i in range(100)}
    eng._set_floor()
    assert 6.0 < eng.judge_floor < 11.0
    eng.confirm_q, eng.rng, eng.explore, eng.inflight, eng.judged = deque(), random.Random(0), 0.0, set(), {}
    eng.cand_pq = PQ()
    for k, c in eng.cands.items():
        eng.cand_pq.set(k, c["pred"])
    picked = []
    while True:
        c, _ = eng._next_candidate()
        if c is None:
            break
        picked.append(c["pred"])
        eng.judged[(c["kind"], c["id"])] = 1
    all_preds = [c["pred"] for c in eng.cands.values()] + eng._judged_preds
    assert picked and min(picked) >= eng.judge_floor
    assert abs(sum(p >= eng.judge_floor for p in all_preds) / len(all_preds) - 0.3) < 0.03
    # share 1.0 keeps the old behaviour
    eng.grade_share = 1.0
    eng._set_floor()
    from corpus.lanes import JUDGE_FLOOR
    assert eng.judge_floor == JUDGE_FLOOR


def test_hybrid_share_runs_end_to_end(tmp_path, monkeypatch):
    _clock(monkeypatch)
    _small_world_learner(monkeypatch)
    items, trees = build_snowball_world()
    fake = FakeAnthropic(_diamondish)
    _claude(monkeypatch, fake)
    links = run_long({**SETTINGS, "MAX_SPEND_USD": 2.0, "GRADE_TOP_SHARE": 0.3}, SnapDrive(tmp_path / "d"),
                     FakeGC(), workdir=tmp_path / "w", api=mk_api(items, trees))
    assert links["error"] is None and links["judged"] > 0
