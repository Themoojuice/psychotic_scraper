import datetime as dt
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def ts(y, m, d=1, h=12):
    return int(dt.datetime(y, m, d, h, tzinfo=dt.timezone.utc).timestamp())


# A small synthetic Reddit: (kind, id, author, subreddit, created, title, text)
ROWS = [
    # alice: schizophrenia, discloses in seed sub, posts elsewhere too
    ("post", "p1", "alice_w", "schizophrenia", ts(2020, 1, 3), "Five years on",
     "I was diagnosed with schizophrenia in 2015. Back then I was convinced the TV was sending me hidden "
     "messages and I heard voices telling me my neighbours were watching me. Looking back it felt like the "
     "whole world was a coded puzzle only I could solve. Meds helped a lot."),
    ("comment", "c1", "alice_w", "schizophrenia", ts(2020, 1, 4), None, "Same, the voices were worst at night."),
    ("comment", "c2", "alice_w", "gardening", ts(2020, 2, 10), None, "Tomatoes love this weather."),
    ("comment", "c3", "alice_w", "conspiracy", ts(2019, 12, 20), None, "The government put implants in the water."),
    # bob: bipolar II, two medium disclosures
    ("comment", "c4", "bob_k", "bipolar", ts(2020, 1, 5), None, "I have bipolar 2 and the crashes are brutal."),
    ("comment", "c5", "bob_k", "BipolarReddit", ts(2020, 2, 6), None,
     "My bipolar makes holidays hard. Last mania I didn't sleep for days, spent all my savings and felt invincible, "
     "I thought I was a genius on a special mission. At the time it felt like pure euphoria and racing thoughts."),
    ("comment", "c6", "bob_k", "cooking", ts(2020, 2, 7), None, "Add more garlic."),
    # carol: carer — third party only
    ("post", "p2", "carol_m", "schizophrenia", ts(2020, 1, 8), "Help",
     "My son was diagnosed with schizophrenia last year and I don't know what to do."),
    # dave: question-asker — no disclosure
    ("post", "p3", "dave_r", "psychosis", ts(2020, 1, 9), "Question", "Do I have psychosis? I keep seeing shadows."),
    # erin: gangstalking, never discloses -> unlabelled test set
    ("post", "p4", "erin_t", "Gangstalking", ts(2020, 1, 10), "They follow me",
     "Everywhere I go there are people following me and signs in car number plates."),
    # noise
    ("comment", "c7", "[deleted]", "schizophrenia", ts(2020, 1, 11), None, "I was diagnosed with schizophrenia."),
    ("comment", "c8", "AutoModerator", "bipolar", ts(2020, 1, 12), None, "I have bipolar disorder (bot text)."),
    ("comment", "c9", "frank_z", "bipolar", ts(2020, 1, 13), None, "[removed]"),
    ("comment", "c10", "gina_p", "AskReddit", ts(2020, 1, 14), None, "I was diagnosed with bipolar 1 last year."),
    # out of date range
    ("comment", "c11", "alice_w", "schizophrenia", ts(2007, 5, 1), None, "Ancient comment."),
]


def _hf_tables(rows):
    by = {}
    for kind, id_, author, sub, created, title, text in rows:
        y, m = dt.datetime.fromtimestamp(created, dt.timezone.utc).strftime("%Y %m").split()
        by.setdefault((kind, y, m), []).append((id_, author, sub, created, title, text))
    return by


@pytest.fixture
def hf_snapshot(tmp_path):
    root = tmp_path / "hf"
    for (kind, y, m), rs in _hf_tables(ROWS).items():
        folder = root / "data" / ("submissions" if kind == "post" else "comments") / y / m
        folder.mkdir(parents=True)
        if kind == "post":
            t = pa.table({
                "id": [r[0] for r in rs], "author": [r[1] for r in rs], "subreddit": [r[2] for r in rs],
                "title": [r[4] for r in rs], "selftext": [r[5] for r in rs], "score": [1] * len(rs),
                "created_utc": [r[3] for r in rs],
                "created_at": [dt.datetime.fromtimestamp(r[3], dt.timezone.utc) for r in rs],
                "title_length": [len(r[4]) for r in rs], "num_comments": [0] * len(rs),
                "url": [""] * len(rs), "over_18": [False] * len(rs),
                "link_flair_text": [None] * len(rs), "author_flair_text": [None] * len(rs)})
        else:
            t = pa.table({
                "id": [r[0] for r in rs], "author": [r[1] for r in rs], "subreddit": [r[2] for r in rs],
                "body": [r[5] for r in rs], "score": [1] * len(rs), "created_utc": [r[3] for r in rs],
                "created_at": [dt.datetime.fromtimestamp(r[3], dt.timezone.utc) for r in rs],
                "body_length": [len(r[5]) for r in rs], "link_id": ["t3_x"] * len(rs),
                "parent_id": ["t3_x"] * len(rs), "distinguished": [None] * len(rs),
                "author_flair_text": [None] * len(rs)})
        pq.write_table(t, folder / "000.parquet", compression="zstd")
    return root


@pytest.fixture
def zst_dir(tmp_path):
    import zstandard
    folder = tmp_path / "raw"
    folder.mkdir()
    for sub in {r[3] for r in ROWS}:
        for kind, suffix in (("post", "submissions"), ("comment", "comments")):
            lines = []
            for k, id_, author, s, created, title, text in ROWS:
                if s != sub or k != kind:
                    continue
                obj = {"id": id_, "author": author, "subreddit": s, "created_utc": str(created), "score": 1}
                if kind == "post":
                    obj.update(title=title, selftext=text)
                else:
                    obj.update(body=text, link_id="t3_x", parent_id="t3_x")
                lines.append(json.dumps(obj))
            if lines:
                data = ("\n".join(lines) + "\n").encode()
                (folder / f"{sub}_{suffix}.zst").write_bytes(zstandard.ZstdCompressor().compress(data))
    return folder


@pytest.fixture
def make_cfg(tmp_path):
    def _make(**over):
        raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
        raw["output_dir"] = str(tmp_path / "out")
        raw["api"]["delay_seconds"] = 0
        for k, v in over.items():
            node = raw
            parts = k.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        p = tmp_path / "config.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return p
    return _make
