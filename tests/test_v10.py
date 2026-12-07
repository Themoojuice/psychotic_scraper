"""v10: the Claude grader (fake Anthropic client): grading, spend cap, tuning, batches, re-grading, end to end."""
import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import duckdb

import corpus.claude_grader as cg
from corpus.judge import store_judgment
from corpus.long_run import run_long
from corpus.store import Store
from tests.test_colab import FakeGC
from tests.test_v7 import SnapDrive, build_snowball_world
from tests.test_v8 import SETTINGS, _clock, mk_api, two_stage_judge


def reply(score, o=2, stance="retrospective"):
    return json.dumps({"evidence": {"onset": "x"}, "score": score, "onset": o, "insight": o, "phenomenology": o,
                       "articulacy": o, "stance": stance, "topics": ["voices", "nonsense"], "note": "n"})


class FakeAnthropic:
    """messages.create and messages.batches, scoring with score_fn(account_text, params)."""

    def __init__(self, score_fn, reject_temperature=False, fail_with=None, reject_thinking_off=False):
        self.score_fn, self.reject_temperature, self.fail_with = score_fn, reject_temperature, fail_with
        self.reject_thinking_off = reject_thinking_off
        self.calls, self.batch_reqs, self.polls = [], {}, {}
        self.messages = NS(create=self._create, batches=NS(create=self._bcreate, retrieve=self._retrieve,
                                                           results=self._results))

    def _msg(self, params):
        acct = params["messages"][0]["content"].split("ACCOUNT:\n", 1)[1]
        thinks = (params.get("thinking") or {}).get("type") != "disabled"
        if thinks and params["max_tokens"] < 2000:      # like Haiku 5.5: it thinks first, and thinking counts
            return NS(content=[NS(type="thinking", thinking="hmm " * 300)], stop_reason="max_tokens",
                      usage=NS(input_tokens=1800, output_tokens=params["max_tokens"], cache_creation_input_tokens=0,
                               cache_read_input_tokens=0))
        return NS(content=[NS(type="thinking", thinking="...")] * thinks + [NS(type="text", text=reply(self.score_fn(acct, params)))],
                  stop_reason="end_turn",
                  usage=NS(input_tokens=1800, output_tokens=150 + 400 * thinks, cache_creation_input_tokens=0,
                           cache_read_input_tokens=0))

    def _create(self, **params):
        params = {**params, **params.pop("extra_body", {})}
        if self.fail_with:
            raise RuntimeError(self.fail_with)
        if self.reject_temperature and "temperature" in params:
            raise RuntimeError("temperature: not supported for this model")
        if self.reject_thinking_off and (params.get("thinking") or {}).get("type") == "disabled":
            raise RuntimeError("thinking.type: 'disabled' is not supported for this model")
        self.calls.append(params)
        return self._msg(params)

    def _bcreate(self, requests):
        bid = f"msgbatch_{len(self.batch_reqs):04d}"
        self.batch_reqs[bid] = list(requests)
        return NS(id=bid)

    def _retrieve(self, bid):
        self.polls[bid] = self.polls.get(bid, 0) + 1
        return NS(processing_status="ended" if self.polls[bid] >= 2 else "in_progress")

    def _results(self, bid):
        for r in self.batch_reqs[bid]:
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=self._msg(r["params"])))


def test_grader_rates_calibrates_and_caps_spend():
    fake = FakeAnthropic(lambda t, p: 6, reject_temperature=True)
    g = cg.Grader(fake, variant="v10_reason", calibration=(1.0, 1.5), budget_usd=0.004, log=lambda m: None)
    d = g.rate("I want to describe how it started.")
    assert d["raw_score"] == 6 and d["score"] == 10.0 and d["model"] == "claude-haiku-5-5 (v10_reason)"
    assert d["topics"] == ["voices"] and d["stance"] == "retrospective"
    assert not g.temperature_ok and "temperature" not in fake.calls[-1]      # model refused it: dropped for good
    assert abs(g.spent - (1800 * 0.10 + 150 * 0.50) / 1e6) < 1e-9
    sys_text = fake.calls[-1]["system"][0]["text"]
    assert fake.calls[-1]["system"][0]["cache_control"] == {"type": "ephemeral"} and '"evidence"' in sys_text
    for _ in range(10):
        g.rate("again")
    assert not g.can_spend() and g.rate("one more") is None        # the cap holds


def test_store_judgment_keeps_the_earlier_grade(tmp_path):
    s = Store(tmp_path / "x.duckdb")
    base = {"onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1, "note": "", "stance": "", "topics": []}
    store_judgment(s, {"kind": "post", "id": "a"}, {**base, "score": 9.0, "model": "google/gemini-3.1-pro"}, "confirm")
    store_judgment(s, {"kind": "post", "id": "a"}, {**base, "score": 7.0, "raw_score": 6.5,
                                                    "model": "claude-haiku-5-5 (v10)"}, "regrade")
    store_judgment(s, {"kind": "post", "id": "a"}, {**base, "score": 7.5, "model": "claude-haiku-5-5 (v10_ex8)"}, "screen")
    row = s.con.execute("SELECT score, model, prev_score, prev_model FROM judgments").fetchall()[0]
    assert row == (7.5, "claude-haiku-5-5 (v10_ex8)", 9.0, "google/gemini-3.1-pro")


def _gold_world(n=25, seed=3):
    rng = random.Random(seed)
    gold, silver = [], []
    for i in range(n):
        q = rng.randint(2, 10)
        gold.append({"k": f"i_{i:012d}", "text": f"gold post {i} quality {q}", "score": float(q), "onset": 2,
                     "insight": 2, "phenomenology": 2, "articulacy": 2, "stance": "retrospective",
                     "note": "why" if i % 2 else ""})
    for i in range(60):
        q = rng.randint(1, 10)
        silver.append({"kind": "post", "id": f"s{i}", "score": float(q), "text": f"silver post {i} quality {q}"})
    return gold, silver


def test_tune_prefers_the_variant_that_agrees_with_brendan():
    gold, silver = _gold_world()
    rng = random.Random(0)

    def score(text, params):
        q = int(text.rsplit("quality ", 1)[1])
        sysp = params["system"][0]["text"]
        good = "WORKED EXAMPLES" in sysp and '"evidence"' in sysp
        noise = 0.3 if good else 3.0          # examples + evidence-first agree best; everything else is noisy
        return max(1, min(10, round(0.5 * q + 2 + rng.gauss(0, noise), 1)))
    fake = FakeAnthropic(score)
    cfg = cg.tune(fake, gold, silver, workers=3, log=lambda m: None)
    assert cfg["variant"] in ("v10_reason_ex8", "v10_reason_ex8_x3") and cfg["chosen_by"] == "your grades"
    assert len(cfg["anchors"]) == 8 and cfg["gold_n"] == 25
    a, b = cfg["calibration"]
    assert b == 1.5 and a + 10 * b >= 9.5        # the grader is compressed (0.5x); equating stretches it back
    best = [r for r in cfg["report"] if r["variant"] == cfg["variant"]][0]
    assert best["n_gold"] == 17 and best["rho_gold"] > 0.8
    md = cg.report_md(cfg)
    assert "(chosen)" in md and "±0.3" in md
    g = cg.grader_from_config(fake, cfg, budget_usd=1.0)
    assert g.variant == cfg["variant"] and "Example 8" in g._system and len(g.anchors) == 8


def test_tune_without_gold_uses_the_old_grades():
    _, silver = _gold_world()
    fake = FakeAnthropic(lambda t, p: max(1, min(10, int(t.rsplit("quality ", 1)[1]))))
    cfg = cg.tune(fake, [], silver, workers=2, log=lambda m: None)
    assert cfg["chosen_by"].startswith("the old grades") and cfg["calibration"] == [0.0, 1.0]
    assert all(cg.VARIANTS[r["variant"]]["anchors"] == 0 for r in cfg["report"])


def test_load_gold_and_anchor_spread():
    gs = {"cases": [{"k": f"k{i}", "x": f"text {i}"} for i in range(20)]}
    grades = {"grades": {f"k{i}": {"score": i % 10 + 1, "note": "n" if i % 3 else ""} for i in range(18)}}
    gold = cg.load_gold(gs, grades)
    assert len(gold) == 18 and gold[0]["text"] == "text 0"
    anchors = cg.select_anchors(gold, 8)
    scores = sorted(a["score"] for a in anchors)
    assert len(anchors) == 8 and scores[0] <= 2 and scores[-1] >= 9
    assert cg.itemkey("se'cret", "post", "abc") == cg.itemkey("secret", "post", "abc")
    assert cg.spearman([1, 2, 2, 3, 4], [1, 2, 3, 3, 5]) > 0.9


def test_backlog_batches_and_engine_glue(tmp_path):
    s = Store(tmp_path / "b.duckdb")
    fake = FakeAnthropic(lambda t, p: 9 if "great" in t else 4)
    g = cg.Grader(fake, variant="v10_reason_ex8_x3", anchors=[{"text": "t", "score": 5}] * 8, budget_usd=1.0,
                  log=lambda m: None)
    bl = cg.Backlog(g, s, log=lambda m: None, chunk=2, poll_every=0)
    items = [{"kind": "post", "id": "p1", "text": "a great account"}, {"kind": "comment", "id": "c1", "text": "meh"},
             {"kind": "post", "id": "p2", "text": "great too"}]
    assert bl.submit(items, why="test") == 3 and len(bl.pending) == 2 and g.committed > 0
    assert len(fake.batch_reqs["msgbatch_0000"]) == 6           # two posts x three samples
    assert bl.poll() == []                                       # still processing
    out = {(k, i): r for k, i, r in bl.poll()}
    assert out[("post", "p1")]["score"] == 9 and out[("comment", "c1")]["score"] == 4
    assert bl.pending == [] and g.committed == 0 and g.spent > 0

    class Eng:          # just what Backlog touches
        def __init__(self):
            self.cands = {("post", "n1"): {"kind": "post", "id": "n1", "text": "great new one", "pred": 7.0},
                          ("post", "n2"): {"kind": "post", "id": "n2", "text": "dull", "pred": 3.0}}
            self.inflight, self.judged, self.recorded = set(), {}, []
            self.judged_session = self.since_fit = 0

        def _record(self, c, stage, r):
            self.inflight.discard((c["kind"], c["id"]))
            self.recorded.append((c["id"], r["score"]))
            self.cands.pop((c["kind"], c["id"]))
    base = {"onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1, "note": "", "stance": "", "topics": []}
    s.con.execute("INSERT INTO items (kind, id, author, subreddit, created_utc, title, body, score, link_id, parent_id, "
                  "source) VALUES ('post', 'old1', 'u', 'Psychosis', 0, 'T', 'a great old account', 1, '', '', 'x')")
    store_judgment(s, {"kind": "post", "id": "old1"}, {**base, "score": 8.0, "model": "google/gemini-3.6-flash"}, "screen")
    e = Eng()
    bl.kickoff(e)
    assert ("post", "n1") in e.inflight and len(bl.pending) >= 1
    bl.poll_into(e)                                              # first poll: still processing
    bl.poll_into(e)
    assert sorted(e.recorded) == [("n1", 9), ("n2", 4)] and e.judged[("post", "old1")] == 9
    row = s.con.execute("SELECT score, model, prev_score, stage FROM judgments WHERE id = 'old1'").fetchall()[0]
    assert row[0] == 9 and row[1].startswith("claude-haiku-5-5") and row[2] == 8.0 and row[3] == "regrade"


def test_claude_judge_stops_on_billing_errors():
    g = cg.Grader(FakeAnthropic(lambda t, p: 5, fail_with="Your credit balance is too low"), budget_usd=1,
                  log=lambda m: None)
    j = cg.ClaudeJudge(g, log=lambda m: None)
    assert j.available() and j.rate("x") is None and not j.available()


def _claude(monkeypatch, fake):
    import itertools
    import time as _t
    monkeypatch.setattr(cg, "api_key", lambda: "sk-test")
    monkeypatch.setattr(cg, "make_client", lambda k: fake)
    tick = itertools.count(0, 60)          # batch checks are spaced in real time; let the test's time fly
    monkeypatch.setattr(cg, "time", NS(monotonic=lambda: next(tick), sleep=lambda s: None, time=_t.time))


def _diamondish(text, params):
    return 9.5 if "closest analogy" in text else 5


def test_v10_end_to_end_claude_grades_and_batches(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = build_snowball_world()
    fake = FakeAnthropic(_diamondish)
    _claude(monkeypatch, fake)
    drive, gc = SnapDrive(tmp_path / "drive"), FakeGC()
    links = run_long({**SETTINGS, "MAX_SPEND_USD": 2.0}, drive, gc, workdir=tmp_path / "w", api=mk_api(items, trees))
    assert links["error"] is None and links["diamonds"] >= 5
    run = tmp_path / "w" / links["run_name"]
    con = duckdb.connect(str(run / "data" / "_private" / "corpus.duckdb"), read_only=True)
    models = dict(con.execute("SELECT model, count(*) FROM judgments GROUP BY 1").fetchall())
    spent = float(con.execute("SELECT value FROM state WHERE key = 'claude:spent_usd'").fetchall()[0][0])
    con.close()
    assert set(models) == {"claude-haiku-5-5 (v11_reason)"} and spent > 0
    assert not fake.batch_reqs and fake.calls       # a fresh run has no backlog: the live judge grades as it goes
    st = Path([v for v in drive.store.values() if v["name"] == "status.txt"][0]["snap"]).read_text()
    assert "grading with claude-haiku-5-5" in st and "Claude US$" in st and "DONE" in st
    dia = {t.title: t for t in gc.sheets[0].tabs}["diamonds"].cells
    assert dia[1][dia[0].index("judged_by")].startswith("claude-haiku-5-5")


def test_v10_resume_regrades_gemini_and_tunes_on_gold(tmp_path, monkeypatch):
    _clock(monkeypatch)
    items, trees = build_snowball_world()
    drive = SnapDrive(tmp_path / "drive")
    judge, _ = two_stage_judge()
    l1 = run_long({**SETTINGS, "RUN_HOURS": 0.5}, drive, FakeGC(), workdir=tmp_path / "w1",
                  api=mk_api(items, trees), judge=judge)
    folder = [fid for fid, v in drive.store.items() if v["name"] == l1["run_name"]][0]
    # Brendan's grading set and grades, as the reader and Claude leave them in the run folder
    con = duckdb.connect(str(tmp_path / "w1" / l1["run_name"] / "data" / "_private" / "corpus.duckdb"), read_only=True)
    secret = con.execute("SELECT value FROM state WHERE key = 'secret_key'").fetchall()[0][0]
    rows = con.execute("SELECT j.kind, j.id, j.score, coalesce(i.title || chr(10) || chr(10), '') || i.body "
                       "FROM judgments j JOIN items i USING (kind, id) LIMIT 30").fetchall()
    con.close()
    cases = [{"k": cg.itemkey(secret, k, i), "x": t} for k, i, _, t in rows]
    grades = {"set": "gs1", "grades": {c["k"]: {"score": 9 if "closest analogy" in c["x"] else 4, "note": "x"}
                                       for c in cases}}
    from corpus.gexport import _media_for
    for name, obj in (("grading_set.json", {"name": "gs1", "cases": cases}), ("gold_grades.json", grades)):
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        drive.files().create(body={"name": name, "parents": [folder]}, media_body=_media_for(p)).execute()
    fake = FakeAnthropic(_diamondish)
    _claude(monkeypatch, fake)
    l2 = run_long({**SETTINGS, "RUN_HOURS": 0.5, "RESUME": "resume latest"}, drive, FakeGC(),
                  workdir=tmp_path / "w2", api=mk_api(items, trees))
    assert l2["resumed"] and l2["error"] is None
    con = duckdb.connect(str(tmp_path / "w2" / l2["run_name"] / "data" / "_private" / "corpus.duckdb"),
                         read_only=True)
    left = con.execute("SELECT count(*) FROM judgments WHERE model NOT LIKE 'claude%'").fetchall()[0][0]
    kept = con.execute("SELECT count(*) FROM judgments WHERE prev_model IN ('flash', 'pro')").fetchall()[0][0]
    con.close()
    assert left == 0 and kept >= l1["judged"] - 2              # every Gemini grade re-graded, the old one kept
    assert fake.batch_reqs                                     # ...in bulk, through the Batches API
    names = {v["name"]: v for v in drive.store.values()}
    assert "grader_config.json" in names and "grader_tuning.md" in names
    conf = json.loads(Path(names["grader_config.json"]["snap"]).read_text())
    assert conf["gold_n"] == len(cases) and conf["chosen_by"] == "your grades"


def test_thinking_is_switched_off_and_cut_off_replies_recover():
    """v10.0's bug: Haiku 5.5 thinks first and the thinking ate a 350-token cap, so replies were cut off."""
    fake = FakeAnthropic(lambda t, p: 7)
    g = cg.Grader(fake, variant="v10", budget_usd=1, log=lambda m: None)
    assert g.rate("an account")["score"] == 7
    assert fake.calls[-1]["thinking"] == {"type": "disabled"} and fake.calls[-1]["max_tokens"] == 500
    # a model that won't switch thinking off: it gets room to think, briefly
    fake2 = FakeAnthropic(lambda t, p: 6, reject_thinking_off=True)
    g2 = cg.Grader(fake2, variant="v10", budget_usd=1, log=lambda m: None)
    assert g2.rate("an account")["score"] == 6 and not g2.thinking_ok
    assert "thinking" not in fake2.calls[-1] and fake2.calls[-1]["max_tokens"] >= 4000
    assert fake2.calls[-1]["output_config"] == {"effort": "low"}
    # thinking variant: adaptive, low effort, no temperature
    g3 = cg.Grader(fake, variant="v10_think", budget_usd=1, log=lambda m: None)
    assert g3.rate("x")["score"] == 7
    assert fake.calls[-1]["thinking"] == {"type": "adaptive"} and "temperature" not in fake.calls[-1]
    # a reply cut off anyway is retried once with plenty of room
    g4 = cg.Grader(fake, variant="v10", budget_usd=1, log=lambda m: None)
    g4.params = lambda text, sample=0, max_tokens=None: {**cg.Grader.params(g4, text, sample, max_tokens),
                                                          "thinking": {"type": "adaptive"}}
    assert g4.rate("y")["score"] == 7 and g4.truncated == 1 and fake.calls[-1]["max_tokens"] == 8000


def test_tune_refuses_unreadable_replies():
    gold, silver = _gold_world()

    class Garbled(FakeAnthropic):
        def _msg(self, params):
            m = super()._msg(params)
            return NS(content=[NS(type="text", text="I think this is a 7")], stop_reason="end_turn", usage=m.usage)
    import pytest
    with pytest.raises(RuntimeError, match="couldn't be read"):
        cg.tune(Garbled(lambda t, p: 5), gold, silver[:12], variants=["v9", "v10"], workers=2, log=lambda m: None)


def test_calibration_never_caps_out_diamonds():
    """v10.1 fitted 2.89 + 0.60 x raw on weak agreement: a raw 10 became 8.9, so no diamonds were possible."""
    import random as _r
    rng = _r.Random(1)
    his = [rng.randint(4, 9) for _ in range(17)]
    raw = [rng.randint(2, 10) for _ in range(17)]          # barely related
    assert cg.fit_calibration(raw, his) == (0.0, 1.0)       # too weak to calibrate on: own scale stands
    good = [h + rng.choice([-1, 0, 0, 1]) - 1 for h in his]
    a, b = cg.fit_calibration(good, his)
    assert a + 10 * b >= 9.5 and 0.7 <= b <= 1.5
    assert cg.sane_calibration([2.89, 0.60]) == (0.0, 1.0) and cg.sane_calibration([0.5, 1.0]) == (0.5, 1.0)
    g = cg.grader_from_config(FakeAnthropic(lambda t, p: 10), {"variant": "v10", "calibration": [2.89, 0.6]},
                              budget_usd=1, log=lambda m: None)
    assert g.calibration == (0.0, 1.0) and g.rate("x")["score"] == 10


def test_v11_severity_and_recall_cues():
    from corpus.nuggets import score_text
    base = ("Looking back, when I was psychotic I genuinely believed the neighbours were reading my thoughts. "
            "At the time I was convinced it was real. It started slowly with not sleeping and colours seemed brighter. "
            "I now realise none of it was real and I've been stable for two years. ") * 3
    severe = base + ("I was sectioned and spent six weeks on a locked ward. My mum later told me I had been talking to the "
                     "TV for days, and apparently I tried to walk into traffic. I don't remember most of the first week.")
    mild = base + "Mostly it was panic attacks and intrusive thoughts, and sleep paralysis at night. Am I psychotic?"
    a, b, c = score_text(base), score_text(severe), score_text(mild)
    assert b["n_severe"] >= 2 and b["n_relayed"] >= 2 and b["diamond_pre"] > a["diamond_pre"] + 2
    assert c["n_mild"] >= 2 and c["diamond_pre"] < a["diamond_pre"]


def test_v11_rubric_grades_severity(tmp_path):
    from corpus.judge import parse_judgment
    d = parse_judgment('{"score": 9, "severity": 3, "onset": 2, "insight": 3, "phenomenology": 3, "articulacy": 2}')
    assert d["severity"] == 3.0 and parse_judgment('{"score": 5}')["severity"] is None
    fake = FakeAnthropic(lambda t, p: 8)
    g = cg.Grader(fake, variant="v11_reason", budget_usd=1, log=lambda m: None)
    assert "SEVERE episodes" in g._system and '"severity": n' in g._system and "Example" not in g._system
    s = Store(tmp_path / "s.duckdb")
    r = {**d, "model": g.label, "note": "", "stance": "retrospective", "topics": []}
    store_judgment(s, {"kind": "post", "id": "x"}, r, "screen")
    assert s.con.execute("SELECT severity FROM judgments").fetchall()[0][0] == 3.0
    gold, silver = _gold_world()
    cfg = cg.tune(fake, gold, silver[:20], workers=2, log=lambda m: None,
                  variants=[v for v, x in cg.VARIANTS.items() if x["rubric"] == cg.CURRENT_RUBRIC])
    assert cfg["variant"].startswith("v11") and cfg["anchors"] == [] and cfg["report"][0]["n_gold"] == 25
