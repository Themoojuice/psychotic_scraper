"""Pipeline stages: check-subs, seed, label, histories, status."""
from __future__ import annotations

import hashlib
import secrets
import time
from pathlib import Path

from .config import Config
from .labeller import PREFILTER_SQL, analyse
from .sources import ArcticShiftAPI, HFShards, iter_local_files, iter_local_records, normalise
from .store import Store


LOG_FILE: Path | None = None


def set_log_file(path: Path | None) -> None:
    global LOG_FILE
    LOG_FILE = Path(path) if path else None


def log(msg: str) -> None:
    print(msg, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")


# ------------------------------------------------------------------ helpers
def secret_key(cfg: Config) -> str:
    p = cfg.private_dir / "secret.key"
    if not p.exists():
        p.write_text(secrets.token_hex(32), encoding="utf-8")
    return p.read_text(encoding="utf-8").strip()


def pseudo(cfg: Config, author: str) -> str:
    return "u_" + hashlib.sha256((secret_key(cfg) + author.lower()).encode()).hexdigest()[:12]


def make_api(cfg: Config) -> ArcticShiftAPI:
    return ArcticShiftAPI(
        cfg.get("api.base_url", "https://arctic-shift.photon-reddit.com"),
        delay=float(cfg.get("api.delay_seconds", 1.0)),
        timeout=float(cfg.get("api.timeout_seconds", 60)),
        page_limit=int(cfg.get("api.page_limit", 100)),
        max_retries=int(cfg.get("api.max_retries", 8)),
        log=log,
    )


def make_hf(cfg: Config) -> HFShards:
    return HFShards(
        list(cfg.get("hf.repo_ids", ["open-index/arctic", "Dk587/arctic"])),
        work_dir=cfg.private_dir,
        local_snapshot_dir=cfg.path("hf.local_snapshot_dir"),
        keep_downloads=bool(cfg.get("hf.keep_downloads", False)),
        log=log,
    )


def _kinds(cfg: Config, stage: str) -> list[str]:
    ks = cfg.get(f"{stage}.kinds", ["posts", "comments"]) or ["posts", "comments"]
    return ["post" if k.startswith("post") or k.startswith("sub") else "comment" for k in ks]


def _register_filters(cfg: Config, store: Store) -> None:
    con = store.con
    con.execute("CREATE OR REPLACE TEMP TABLE _seed AS SELECT lower(unnest(?::VARCHAR[])) AS name",
                [cfg.all_seed_subs() or ["__none__"]])
    con.execute("CREATE OR REPLACE TEMP TABLE _excl AS SELECT unnest(?::VARCHAR[]) AS a",
                [list(cfg.get("exclude_authors", []) or []) or ["__none__"]])


def _author_ok_sql(cfg: Config) -> str:
    suffixes = cfg.get("exclude_author_suffixes", []) or []
    parts = ["author IS NOT NULL", "author NOT IN (SELECT a FROM _excl)"]
    parts += [f"NOT suffix(author, '{s.replace(chr(39), '')}')" for s in suffixes]
    return " AND ".join(parts)


def _hf_pass(cfg: Config, store: Store, where: str, tag: str, source: str) -> None:
    hf = make_hf(cfg)
    after, before, s_ym, e_ym = cfg.date_bounds()
    for kind in _kinds(cfg, "seed" if tag.startswith("seed") else "histories"):
        shards = hf.shards(kind, s_ym, e_ym)
        todo = [s for s in shards if not store.get_state(f"{tag}:{s}")]
        log(f"[hf] {kind}s: {len(shards)} shards in range, {len(todo)} to do")
        for i, shard in enumerate(todo, 1):
            t0 = time.time()
            local = hf.fetch(shard)
            inner = HFShards.select_sql(kind, local, source)
            sql = (f"SELECT * FROM ({inner}) WHERE {where} AND {_author_ok_sql(cfg)} "
                   f"AND created_utc >= {after} AND created_utc < {before} "
                   f"AND NOT (kind = 'comment' AND (body IS NULL OR body IN ('[removed]', '[deleted]')))")
            added = store.insert_items_sql(sql)
            store.set_state(f"{tag}:{shard}", "done")
            hf.release(local)
            log(f"  [{i}/{len(todo)}] {shard}: +{added} ({time.time() - t0:.0f}s)")


def _local_pass(cfg: Config, store: Store, folder: Path, keep, tag: str, source: str) -> None:
    after, before, *_ = cfg.date_bounds()
    files = list(iter_local_files(folder))
    if not files:
        log(f"[local] no .zst/.jsonl/.ndjson/.json files found under {folder}")
        return
    for path, hint in files:
        key = f"{tag}:{path.name}:{path.stat().st_size}"
        if store.get_state(key):
            log(f"[local] skip (done) {path.name}")
            continue
        batch, added, n = [], 0, 0
        for kind, raw in iter_local_records(path, hint):
            n += 1
            row = normalise(raw, kind, source)
            if not row or cfg.is_excluded_author(row["author"]):
                continue
            if not (after <= row["created_utc"] < before) or not keep(row):
                continue
            batch.append(row)
            if len(batch) >= 5000:
                added += store.insert_items(batch); batch = []
        added += store.insert_items(batch)
        store.set_state(key, "done")
        log(f"[local] {path.name}: read {n:,}, kept +{added:,}")


# ------------------------------------------------------------------ stages
def check_subs(cfg: Config) -> None:
    api = make_api(cfg)
    for group, subs in cfg.seed_subs().items():
        log(f"{group}:")
        for s in subs:
            try:
                info = api.subreddit_info(s)
            except Exception as e:  # noqa: BLE001
                log(f"  r/{s:<24} ERROR {e}")
                continue
            if not info:
                log(f"  r/{s:<24} NOT FOUND — check spelling")
                continue
            subs_n = info.get("subscribers")
            name = info.get("display_name") or info.get("subreddit") or s
            log(f"  r/{name:<24} subscribers={subs_n}")


def seed(cfg: Config, store: Store, backend: str) -> None:
    after, before, *_ = cfg.date_bounds()
    _register_filters(cfg, store)
    if backend == "api":
        api = make_api(cfg)
        for sub in cfg.all_seed_subs():
            for kind in _kinds(cfg, "seed"):
                key = f"seed:api:{sub.lower()}:{kind}"
                if store.get_state(key + ":done"):
                    log(f"[api] r/{sub} {kind}s already complete"); continue
                cursor = int(store.get_state(key, str(after)))
                log(f"[api] r/{sub} {kind}s from {time.strftime('%Y-%m-%d', time.gmtime(cursor))}")
                pages = got = 0
                for raw_items, cur in api.paginate(kind, subreddit=sub, after=cursor, before=before):
                    rows = [r for r in (normalise(x, kind, "seed:api") for x in raw_items)
                            if r and not cfg.is_excluded_author(r["author"])]
                    got += store.insert_items(rows)
                    store.set_state(key, str(cur))
                    pages += 1
                    if pages % 25 == 0:
                        log(f"    ... {got:,} items, up to {time.strftime('%Y-%m-%d', time.gmtime(cur))}")
                store.set_state(key + ":done", "1")
                log(f"  r/{sub} {kind}s: +{got:,}")
    elif backend == "local":
        folder = cfg.path("seed.local_dir", "data/raw")
        subs = {s.lower() for s in cfg.all_seed_subs()}
        _local_pass(cfg, store, folder, lambda r: (r["subreddit"] or "").lower() in subs, "seed:local", "seed:local")
    elif backend == "hf":
        _hf_pass(cfg, store, "lower(subreddit) IN (SELECT name FROM _seed)", "seed:hf", "seed:hf")
    else:
        raise SystemExit(f"unknown seed backend {backend!r}")


def label(cfg: Config, store: Store) -> None:
    con = store.con
    con.execute("DELETE FROM disclosures"); con.execute("DELETE FROM third_party")
    cur = con.execute(
        "SELECT kind, id, author, created_utc, subreddit, "
        "coalesce(title, '') || chr(10) || coalesce(body, '') AS text FROM items "
        "WHERE regexp_matches(lower(coalesce(title, '') || ' ' || coalesce(body, '')), ?)",
        [PREFILTER_SQL])
    n = nd = nt = 0
    d_rows, t_rows = [], []
    while True:
        chunk = cur.fetchmany(5000)
        if not chunk:
            break
        for kind, id_, author, ts, sub, text in chunk:
            n += 1
            ds, tps = analyse(text)
            for d in ds:
                d_rows.append((kind, id_, author, ts, sub, d.category, d.group, d.confidence, d.pattern, d.matched, d.sentence))
            for t in tps:
                t_rows.append((kind, id_, author, ts, sub, t.category, t.sentence))
    _bulk(con, "disclosures", ["kind", "id", "author", "created_utc", "subreddit", "category", "grp",
                               "confidence", "pattern", "matched", "sentence"], d_rows)
    _bulk(con, "third_party", ["kind", "id", "author", "created_utc", "subreddit", "category", "sentence"], t_rows)
    nd, nt = len(d_rows), len(t_rows)
    log(f"[label] scanned {n:,} candidate items -> {nd:,} first-person disclosures, {nt:,} third-party mentions")
    for row in con.execute(
            "SELECT confidence, count(*), count(DISTINCT author) FROM disclosures GROUP BY 1 ORDER BY 1").fetchall():
        log(f"  {row[0]:<7} {row[1]:>8,} disclosures from {row[2]:>7,} users")
    log(f"  qualifying users: {len(qualifying_authors(cfg, store)):,}")


def _bulk(con, table: str, cols: list[str], rows: list[tuple]) -> None:
    if not rows:
        return
    import pyarrow as pa
    t = pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)})
    con.register("_bulk_rows", t)
    try:
        con.execute(f"INSERT INTO {table} SELECT * FROM _bulk_rows")
    finally:
        con.unregister("_bulk_rows")


def qualifying_authors(cfg: Config, store: Store) -> list[str]:
    hi = int(cfg.get("labelling.min_high_disclosures", 1))
    med = int(cfg.get("labelling.min_medium_disclosures", 2))
    low = bool(cfg.get("labelling.include_low", False))
    rows = store.con.execute(f"""
        SELECT author FROM (
          SELECT author,
                 count(DISTINCT id) FILTER (WHERE confidence = 'high')   AS h,
                 count(DISTINCT id) FILTER (WHERE confidence = 'medium') AS m,
                 count(DISTINCT id) FILTER (WHERE confidence = 'low')    AS l
          FROM disclosures GROUP BY author)
        WHERE h >= {hi} OR m >= {med} {"OR l >= 1" if low else ""}
        ORDER BY author""").fetchall()
    return [r[0] for r in rows if not cfg.is_excluded_author(r[0])]


def select_targets(cfg: Config, store: Store, max_authors: int | None, stratify: bool = False) -> list[str]:
    authors = qualifying_authors(cfg, store)
    seed_ = str(cfg.get("histories.random_seed", 42))
    authors.sort(key=lambda a: hashlib.sha256((seed_ + a).encode()).hexdigest())  # stable random order
    if stratify and authors:
        grp = dict(store.con.execute(
            "SELECT author, arg_max(grp, created_utc) FROM disclosures "
            "WHERE confidence IN ('high', 'medium') GROUP BY 1").fetchall())
        buckets: dict[str, list[str]] = {}
        for a in authors:
            buckets.setdefault(grp.get(a, "other"), []).append(a)
        order = sorted(buckets, key=lambda g: -len(buckets[g]))
        mixed = []
        for i in range(max(len(b) for b in buckets.values())):
            for g in order:
                if i < len(buckets[g]):
                    mixed.append(buckets[g][i])
        authors = mixed      # round-robin across diagnosis groups
    if max_authors:
        authors = authors[:max_authors]
    store.con.execute("DELETE FROM targets")
    if authors:
        store.con.executemany("INSERT INTO targets (author) VALUES (?)", [(a,) for a in authors])
    return authors


def histories(cfg: Config, store: Store, backend: str, max_authors: int | None,
              deadline: float | None = None, stratify: bool = False,
              api: ArcticShiftAPI | None = None, authors: list[str] | None = None,
              source: str = "history:api", tick=None, cap_override: int | None = None, quiet: bool = False) -> None:
    if authors is None:
        authors = select_targets(cfg, store, max_authors, stratify=stratify)
    else:
        authors = [a for a in authors if not cfg.is_excluded_author(a)][: max_authors or None]
        if authors:
            store.con.executemany("INSERT OR IGNORE INTO targets (author) VALUES (?)", [(a,) for a in authors])
    if not quiet:
        log(f"[histories] {len(authors):,} target users (backend={backend})")
    if not authors:
        log("  nothing to do — run `label` first"); return
    after, before, *_ = cfg.date_bounds()
    cap = cap_override or cfg.get("histories.max_items_per_author", 3000)
    _register_filters(cfg, store)
    if backend == "api":
        api = api or make_api(cfg)
        for i, a in enumerate(authors, 1):
            if deadline is not None and time.monotonic() > deadline:
                log(f"  time budget reached after {i - 1} of {len(authors)} users")
                break
            if tick:
                tick()
            pid = pseudo(cfg, a)
            for kind in _kinds(cfg, "histories"):
                key = f"hist:api:{a}:{kind}"
                if store.get_state(key + ":done"):
                    continue
                cursor = int(store.get_state(key, str(after)))
                got = 0
                try:
                    for raw_items, cur in api.paginate(kind, author=a, after=cursor, before=before,
                                                       max_items=int(cap) if cap else None, deadline=deadline):
                        rows = [r for r in (normalise(x, kind, source) for x in raw_items) if r]
                        got += store.insert_items(rows)
                        store.set_state(key, str(cur))
                except Exception as e:  # noqa: BLE001 — one user's failure shouldn't end the stage
                    log(f"  [{i}/{len(authors)}] {pid} {kind}s: skipped after error ({str(e)[:80]}); kept +{got:,}")
                    continue
                if deadline is not None and time.monotonic() > deadline:
                    log(f"  [{i}/{len(authors)}] {pid} {kind}s +{got:,} (cut short by time budget)")
                    break
                store.set_state(key + ":done", "1")
                log(f"  [{i}/{len(authors)}] {pid} {kind}s +{got:,}")
    elif backend == "hf":
        tag = "hist:hf:" + hashlib.sha256("|".join(sorted(authors)).encode()).hexdigest()[:10]
        log(f"  target-set id {tag} (changing the target set triggers a fresh pass)")
        _hf_pass(cfg, store, "author IN (SELECT author FROM targets)", tag, "history:hf")
    elif backend == "local":
        folder = cfg.path("histories.local_dir", "data/raw_users")
        aset = set(authors)
        _local_pass(cfg, store, folder, lambda r: r["author"] in aset, "hist:local", "history:local")
    else:
        raise SystemExit(f"unknown histories backend {backend!r}")
    if not quiet:
        log("  done — re-run `label` to pick up disclosures made outside the seed subreddits")


def status(cfg: Config, store: Store) -> None:
    con = store.con
    log(f"database: {store.path}")
    log(f"items: {store.count_items():,}")
    for src, n in con.execute("SELECT source, count(*) FROM items GROUP BY 1 ORDER BY 1").fetchall():
        log(f"  {src:<16} {n:>10,}")
    log("seed subreddits:")
    for sub, n, u in con.execute(
            "SELECT subreddit, count(*), count(DISTINCT author) FROM items WHERE lower(subreddit) IN "
            "(SELECT lower(unnest(?::VARCHAR[]))) GROUP BY 1 ORDER BY 2 DESC",
            [cfg.all_seed_subs() or ["__none__"]]).fetchall():
        log(f"  r/{sub:<22} {n:>9,} items  {u:>7,} users")
    nd = con.execute("SELECT count(*), count(DISTINCT author) FROM disclosures").fetchall()[0]
    log(f"disclosures: {nd[0]:,} from {nd[1]:,} users; qualifying users: {len(qualifying_authors(cfg, store)):,}")
    for g, n in con.execute(
            "SELECT grp, count(DISTINCT author) FROM disclosures GROUP BY 1 ORDER BY 2 DESC").fetchall():
        log(f"  {g:<16} {n:>7,} users")
    log(f"history targets: {con.execute('SELECT count(*) FROM targets').fetchall()[0][0]:,}")
