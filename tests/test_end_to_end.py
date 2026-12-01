import csv

import duckdb
import pyarrow.parquet as pq

from corpus.__main__ import main


def _users(out):
    with open(out / "exports" / "users.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check_exports(out):
    users = _users(out)
    groups = sorted(u["latest_group"] for u in users)
    # alice (sz_spectrum, high) + bob (bipolar, 2 x medium) + gina (bipolar_1, found only in history)
    assert "sz_spectrum" in groups and "bipolar" in groups
    assert all(u["pseudo_id"].startswith("u_") for u in users)
    exp = out / "exports"
    blob = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in exp.glob("*.csv")) + \
        (exp / "quote_bank.md").read_text(encoding="utf-8")
    for name in ("alice_w", "bob_k", "carol_m", "AutoModerator"):
        assert name not in blob, f"raw username leaked: {name}"
    tl = pq.read_table(exp / "timeline.parquet").to_pandas()
    assert set(tl["pseudo_id"]) == {u["pseudo_id"] for u in users}
    assert "c11" not in set(tl["item_key"])        # out-of-range item never collected
    qb = (exp / "quote_bank.md").read_text(encoding="utf-8")
    assert "voices" in qb and "invincible" in qb
    return users, tl


def test_hf_backend_end_to_end(hf_snapshot, make_cfg, tmp_path, capsys):
    cfg = make_cfg(**{"hf.local_snapshot_dir": str(hf_snapshot), "seed.backend": "hf", "histories.backend": "hf"})
    main(["--config", str(cfg), "seed"])
    main(["--config", str(cfg), "label"])
    out = tmp_path / "out"
    con = duckdb.connect(str(out / "_private" / "corpus.duckdb"))
    authors = {r[0] for r in con.execute("SELECT DISTINCT author FROM items").fetchall()}
    con.close()
    assert "[deleted]" not in authors and "AutoModerator" not in authors
    assert "gina_p" not in authors                 # AskReddit isn't a seed sub
    main(["--config", str(cfg), "histories"])
    main(["--config", str(cfg), "label"])
    main(["--config", str(cfg), "export"])
    users, tl = _check_exports(out)
    assert len(users) == 2                         # alice, bob (carol = carer, dave = question)
    alice = [u for u in users if u["latest_group"] == "sz_spectrum"][0]
    assert int(alice["n_items"]) == 4              # seed + gardening + conspiracy (2007 excluded)
    assert alice["n_third_party_mentions"] == "0"
    assert pq.read_table(out / "exports" / "unlabelled_test.parquet").num_rows == 1   # erin only (dave posts in a labelled sub)
    # resumability: a second seed pass adds nothing and skips done shards
    main(["--config", str(cfg), "seed"])
    assert "0 to do" in capsys.readouterr().out


def test_local_zst_backend(zst_dir, make_cfg, tmp_path):
    cfg = make_cfg(**{"seed.local_dir": str(zst_dir), "histories.local_dir": str(zst_dir)})
    main(["--config", str(cfg), "seed", "--backend", "local"])
    main(["--config", str(cfg), "label"])
    main(["--config", str(cfg), "histories", "--backend", "local"])
    main(["--config", str(cfg), "label"])
    main(["--config", str(cfg), "export"])
    users, _ = _check_exports(tmp_path / "out")
    assert len(users) == 2


def test_carer_flagged(hf_snapshot, make_cfg, tmp_path):
    cfg = make_cfg(**{"hf.local_snapshot_dir": str(hf_snapshot)})
    main(["--config", str(cfg), "seed", "--backend", "hf"])
    main(["--config", str(cfg), "label"])
    con = duckdb.connect(str(tmp_path / "out" / "_private" / "corpus.duckdb"))
    assert con.execute("SELECT author FROM third_party").fetchall() == [("carol_m",)]
    assert con.execute("SELECT count(*) FROM disclosures WHERE author = 'carol_m'").fetchall()[0][0] == 0
