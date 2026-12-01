"""Reader data bundle (browser_export) and the judge's handling of Colab's AI usage limit."""
import csv
import json

from corpus.browser_export import build_records, write_shards
from corpus.judge import Judge


def _csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


NUG_H = ["rank", "label", "nugget_score", "pseudo_id", "self_disclosed_group", "subreddit", "date", "kind", "words",
         "upvotes", "vote_percentile", "hindsight_cues", "recovery_cues", "experience_cues", "found_via", "item_key", "text"]
DIA_H = ["rank", "tier", "judge_score", "stance", "onset", "insight", "phenomenology", "articulacy", "judge_note",
         "judged_by", "diamond_prescore", "pseudo_id", "self_disclosed_group", "subreddit", "date", "kind", "words",
         "found_via", "onset_cues", "insight_cues", "item_key", "text"]


def test_records_merge_and_shard(tmp_path):
    _csv(tmp_path / "nuggets.csv", NUG_H, [
        [1, "nugget", 6.1, "u_a", "psychosis_state", "Psychosis", "2022-01-01", "post", 900, 3, .5, "", "", 4, "seed:post_sweep", "i_1", "Looking back " * 300],
        [2, "partial", 2.0, "u_b", "", "bipolar", "2021-01-01", "comment", 120, 1, .2, "", "", 1, "seed:post_sweep", "i_2", "partial text"],
        [3, "nugget", 5.0, "u_c", "", "bipolar", "2020-01-01", "comment", 300, 1, .2, "", "", 1, "snowball:writer", "i_3", "x " * 20000]])
    _csv(tmp_path / "gold_dust.csv", NUG_H, [[1, "gold dust", 3.0, "u_d", "", "schizophrenia", "2019-05-05", "post", 80, 1, .1, "", "", 2, "seed:post_sweep", "i_4", "they are watching"]])
    _csv(tmp_path / "diamonds.csv", DIA_H, [
        [1, "diamond", 9.5, "retrospective", 3, 3, 3, 3, "vivid", "pro", 8.0, "u_a", "psychosis_state", "Psychosis", "2022-01-01", "post", 900, "seed:post_sweep", "", "", "i_1", "Looking back " * 300],
        [2, "near-diamond (awaiting check)", 8.0, "current", 2, 1, 3, 2, "x", "flash", 6.0, "u_e", "", "Psychosis", "2023-01-01", "post", 400, "harvest:asks", "", "", "i_5", "onset now"]])
    recs = build_records(tmp_path, predict=lambda texts: [7.0] * len(texts))
    keys = [r["k"] for r in recs]
    assert keys[:2] == ["i_1", "i_5"]                  # judged first, best first
    assert "i_2" not in keys and len(keys) == len(set(keys)) == 4
    top = recs[0]
    assert top["s"] == 9.5 and top["st"] == "retrospective" and top["c"] == "nugget" and top["p"] == 7.0 and top["h"] == 6.1
    assert recs[1].get("aw") == 1
    long = next(r for r in recs if r["k"] == "i_3")
    assert len(long["x"]) <= 12010 and long["x"].endswith("[…]")
    paths = write_shards(recs, tmp_path / "out", "run_x", shard_bytes=4000)
    man = json.loads((tmp_path / "out" / "browser_manifest.json").read_text())
    assert man["run"] == "run_x" and man["counts"]["diamond"] == 1 and man["counts"]["near"] == 1
    assert len(man["shards"]) >= 2 and sum(s["n"] for s in man["shards"]) == 4
    got = [r["k"] for s in man["shards"] for r in json.loads((tmp_path / "out" / s["name"]).read_text())["records"]]
    assert got == keys and paths[-1].name == "browser_manifest.json"
    # fewer shards next time: leftovers are removed
    write_shards(recs, tmp_path / "out", "run_x")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["browser_01.json", "browser_manifest.json"]


def test_judge_usage_limit(tmp_path):
    err = RuntimeError("Error code: 403 - {'code': '', 'message': 'The max estimated cost of this operation exceeds your available quota'}")

    def screen(p):
        return '{"score": 8, "onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1, "stance": "current"}'

    def confirm(p):
        raise err
    logs = []
    j = Judge(generate=screen, model="flash", confirm_generate=confirm, confirm_model="pro", log=logs.append, retry_sleep=0)
    assert j.rate("x", stage="confirm") is None and not j.has_confirm and j.available()     # drops the pro model
    assert j.rate("x")["score"] == 8

    def broke(p):
        raise err
    j2 = Judge(generate=broke, model="flash", log=logs.append, retry_sleep=0, pause_seconds=600)
    assert j2.rate("x") is None and not j2.available() and j2.enabled and j2.quota_pauses == 1
    assert any("usage limit" in m for m in logs)


def test_cross_posts_share_a_key():
    from corpus.lanes import dup_keys
    body = "This happened about two years ago when I was nineteen and it changed how I think about my mind. " * 3
    a = dup_keys("Saw Mary on LSD\n" + body, "w1", "post")
    b = dup_keys("Saw Mary\n" + body + " EDIT: thanks all", "w1", "post")
    c = dup_keys("Something else entirely\n" + "A completely different story about voices and sleep loss. " * 4, "w1", "post")
    assert set(a) & set(b) and not set(a) & set(c)
    assert not set(dup_keys("x\n" + body + " different ending here", "w2", "post")) & set(b)  # other writer, one end only


FAMILY = ("My brother was diagnosed with schizophrenia two years ago. Looking back, the first signs were there for "
          "months. He stopped sleeping and started talking about messages in the TV. He was convinced our neighbours "
          "were watching him. He would stay up all night writing. She said he wasn't himself, and we noticed he had "
          "withdrawn from his friends. He refused to eat food mum cooked because he thought it was poisoned. "
          "He was hospitalised after he ran into the street. He's doing much better now on his meds.")


def test_family_accounts_get_their_own_label():
    from corpus.nuggets import score_text
    d = score_text(FAMILY)
    assert d["label"] == "family" and d["family_pre"] > 0 and "first signs" in d["family_cues"]
    own = score_text("Looking back, I was convinced the TV was sending me messages. My mother was diagnosed with "
                     "bipolar years before. At the time I believed I was chosen. I didn't sleep for days and I heard "
                     "voices. I know now it was psychosis; in hindsight the signs were obvious and I have recovered. " * 2)
    assert own["label"] != "family"


def test_topics_parsed_and_filtered():
    from corpus.judge import parse_judgment
    d = parse_judgment('{"score": 9, "onset": 3, "insight": 3, "phenomenology": 3, "articulacy": 3, '
                       '"stance": "retrospective", "topics": ["voices", "Catatonia", "made-up", "voices"], "note": "x"}')
    assert d["topics"] == ["voices", "catatonia"]
    assert parse_judgment('{"score": 9, "onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1, '
                          '"topics": "persecution, insight"}')["topics"] == ["persecution", "insight"]


def test_family_in_reader_bundle(tmp_path):
    _csv(tmp_path / "family.csv", NUG_H, [[1, "family", 2.4, "u_f", "", "SchizoFamilies", "2024-02-02", "post", 300, 4,
                                           .7, "first signs", "", 3, "seed:post_sweep", "i_f", FAMILY]])
    _csv(tmp_path / "diamonds.csv", DIA_H + [], [])
    recs = build_records(tmp_path)
    assert recs and recs[0]["c"] == "family" and recs[0]["h"] == 2.4
    write_shards(recs, tmp_path / "o", "r")
    assert json.loads((tmp_path / "o" / "browser_manifest.json").read_text())["counts"]["family"] == 1


def _fake_google(monkeypatch, secret=None, models=("google/gemini-3.6-flash", "google/gemini-3.1-pro-preview")):
    import sys
    import types
    calls = []
    colab = types.ModuleType("google.colab")
    ai = types.ModuleType("google.colab.ai")
    ai.list_models = lambda: list(models)
    ai.generate_text = lambda prompt, model_name=None: (calls.append(("colab", model_name)) or
                                                        '{"score": 6, "onset": 1, "insight": 1, "phenomenology": 1, "articulacy": 1}')
    ud = types.ModuleType("google.colab.userdata")

    def get(k):
        if secret is None:
            raise KeyError(k)
        return secret
    ud.get = get
    colab.ai, colab.userdata = ai, ud
    genai = types.ModuleType("google.genai")

    class Model:
        def __init__(self, n):
            self.name, self.supported_actions = n, ["generateContent"]

    class Client:
        def __init__(self, api_key):
            self.models = self

        def list(self):
            return [Model(n) for n in ("models/gemini-2.5-flash", "models/gemini-3.6-flash", "models/gemini-3.6-flash-lite",
                                       "models/gemini-3.6-flash-image", "models/gemini-3.1-pro")]

        def generate_content(self, model, contents):
            calls.append(("key", model))
            return types.SimpleNamespace(text='{"score": 8, "onset": 2, "insight": 2, "phenomenology": 2, "articulacy": 2}')
    genai.Client = Client
    google = types.ModuleType("google")
    google.colab, google.genai = colab, genai
    for name, mod in (("google", google), ("google.colab", colab), ("google.colab.ai", ai),
                      ("google.colab.userdata", ud), ("google.genai", genai)):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_judge_prefers_own_key_then_flash_only(monkeypatch):
    calls = _fake_google(monkeypatch, secret="k-123")
    j = Judge(log=lambda m: None, use_confirm=False)
    assert j.model == "gemini-3.6-flash (your API key)" and not j.has_confirm
    assert j.rate("x")["score"] == 8 and calls == [("key", "models/gemini-3.6-flash")]

    calls = _fake_google(monkeypatch, secret=None)
    j2 = Judge(log=lambda m: None, use_confirm=False)
    assert j2.model == "google/gemini-3.6-flash" and not j2.has_confirm       # Pro re-grading off by default
    assert j2.rate("x")["score"] == 6 and calls == [("colab", "google/gemini-3.6-flash")]
    j3 = Judge(log=lambda m: None, use_confirm=True)
    assert j3.has_confirm and j3.confirm_model == "google/gemini-3.1-pro-preview"


# ------------------------------------------------------------------ v9.4: the Drive folder is found by name
class _NameDrive:
    """Just enough of the Drive v3 client for find_project_folder."""
    FOLDER = "application/vnd.google-apps.folder"

    def __init__(self, folders):
        self.items = dict(folders)      # id -> (name, parent)
        self.created = []

    def files(self):
        return self

    def list(self, q="", **kw):
        import re
        name = re.search(r"name = '((?:[^'\\]|\\.)*)'", q)
        parent = re.search(r"'([^']+)' in parents", q)
        contains = re.search(r"name contains '([^']+)'", q)
        out = []
        for fid, (n, par) in self.items.items():
            if name and n != name.group(1).replace("\\'", "'"):
                continue
            if parent and par != parent.group(1):
                continue
            if contains and contains.group(1) not in n:
                continue
            out.append({"id": fid, "name": n})
        return type("X", (), {"execute": lambda self_: {"files": out}})()

    def create(self, body=None, **kw):
        fid = f"new{len(self.created)}"
        self.items[fid] = (body["name"], (body.get("parents") or ["root"])[0])
        self.created.append(fid)
        return type("X", (), {"execute": lambda self_: {"id": fid, "name": body["name"]}})()


def test_find_project_folder_by_name():
    from corpus.gexport import find_project_folder
    d = _NameDrive({"A": ("Psych_scrape", "root"), "B": ("Other", "root")})
    assert find_project_folder(d)["id"] == "A" and not d.created
    # two folders of that name: the one holding runs wins
    d = _NameDrive({"A": ("Psych_scrape", "root"), "C": ("Psych_scrape", "root"), "r1": ("longrun_2026", "C")})
    got = find_project_folder(d)
    assert got["id"] == "C" and got["matches"] == 2
    # none: made in My Drive, unless asked not to
    d = _NameDrive({"B": ("Other", "root")})
    assert find_project_folder(d, create=False) is None
    got = find_project_folder(d, "Bob's runs")
    assert got["created"] and d.items[got["id"]][0] == "Bob's runs"


def test_public_notebook_has_no_folder_id(tmp_path):
    import json, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(root / "build_notebook.py"), "", str(out)], check=True, capture_output=True)
    nb = json.loads(out.read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert 'DRIVE_FOLDER_ID = ""' in src and 'DRIVE_FOLDER_NAME = "Psych_scrape"' in src
    assert "find_project_folder" in src and nb["metadata"]["colab"]["name"] == "nb.ipynb"
    from corpus.long_run import VERSION
    assert f"Ready ({VERSION}" in src
