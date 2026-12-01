"""Keyword topic tags: the Python rules (used in exports) and the reader's copy must stay identical."""
import csv
import re
from pathlib import Path

from corpus.topics import LABELS, TOPICS, keyword_topics

ROOT = Path(__file__).resolve().parents[1]


def _js_topics():
    js = (ROOT / "docs" / "reader" / "index.html").read_text(encoding="utf-8")
    block = js[js.index("const TOPICS = ["):js.index("];", js.index("const TOPICS = ["))]
    rows = re.findall(r'\["(\w+)","([^"]+)",(\d),\[(.*?)\]\],?\n', block)
    return [(s, l, int(n), re.findall(r"/((?:\\/|[^/])+)/", p)) for s, l, n, p in rows]


def test_reader_and_python_rules_match():
    assert _js_topics() == [(s, l, n, list(p)) for s, l, n, p in TOPICS]
    assert len(TOPICS) == 18 and LABELS["catatonia"] == "Catatonia"


def test_keyword_topics():
    t = ("I heard voices telling me to hide. I was paranoid, convinced I was being watched. "
         "Looking back, I realised it started months before: the first signs crept up slowly.")
    tags = keyword_topics(t)
    assert tags[:2] == ["voices", "persecution"] and "insight" in tags and "prodrome" in tags
    assert keyword_topics("I love my dog and went to the beach.") == []
    assert keyword_topics("") == [] and keyword_topics(None) == []
    # "need 2" topics need two different cues
    assert "religious" not in keyword_topics("oh my god what a day")
    assert "religious" in keyword_topics("I believed god chose me and demons were following me")


def test_topic_columns_in_exports(tmp_path):
    from corpus.browser_export import build_records
    head = ["rank", "label", "nugget_score", "pseudo_id", "self_disclosed_group", "subreddit", "date", "kind", "words",
            "upvotes", "vote_percentile", "hindsight_cues", "recovery_cues", "experience_cues", "found_via", "item_key",
            "keyword_topics", "text"]
    with open(tmp_path / "nuggets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerow([1, "nugget", 5, "u_a", "", "psychosis", "2024-01-01", "post", 300, 1, 50, "", "", 1, "x", "i_1",
                    "voices,insight", "text one"])
    recs = build_records(tmp_path)
    assert recs[0]["kt"] == ["voices", "insight"] and "tp" not in recs[0]
