"""Pseudonymised exports. Nothing written here contains a raw username or item id."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .config import Config
from .pipeline import log, qualifying_authors, secret_key
from .store import Store

SCRUB_SQL = (
    "regexp_replace(regexp_replace(regexp_replace(regexp_replace({col}, "
    "'(^|[^A-Za-z0-9_])/?u/[A-Za-z0-9_\\-]+', '\\1u/[user]', 'g'), "
    "'https?://[^\\s)\\]]+', '[link]', 'g'), "
    "'[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{{2,}}', '[email]', 'g'), "
    "'\\+?\\d[\\d \\-]{{7,}}\\d', '[number]', 'g')"
)

MARKERS = {
    "psychosis": [r"voices?", r"hear(?:d|ing)\s+(?:things|voices|my name)", r"hallucinat\w*", r"paranoi\w*",
                  r"delusion\w*", r"convinced", r"watching me", r"following me", r"gang\s?stalk\w*",
                  r"implant\w*", r"telepath\w*", r"broadcast\w*", r"chosen", r"messiah", r"god (?:told|was)",
                  r"the tv", r"\bsigns\b", r"hidden messages?", r"coded", r"simulation", r"aliens?",
                  r"government", r"\b(?:cia|fbi|asio)\b", r"demons?", r"spirits?", r"reading my mind",
                  r"hear my thoughts", r"thoughts (?:weren't|were not) my own", r"inserted", r"poison\w*"],
    "mania": [r"manic", r"mania", r"hypomani\w*", r"euphori\w*", r"racing thoughts", r"(?:didn't|hadn't|no) sleep",
              r"slept (?:for )?\d+ hours", r"spen(?:t|ding)", r"grandios\w*", r"invincible", r"genius",
              r"couldn't stop talking", r"talking (?:so )?fast", r"impulsiv\w*", r"mission", r"special purpose",
              r"so much energy", r"unstoppable", r"enlighten\w*"],
    "experience": [r"\bi (?:felt|believed|thought|knew|was sure|was convinced|realised|realized)\b",
                   r"\bit felt like\b", r"\bat the time\b", r"\blooking back\b", r"\bin hindsight\b"],
}
_MRX = {k: [re.compile(p, re.I) for p in v] for k, v in MARKERS.items()}


def _q(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def _score(text: str) -> tuple[int, list[str]]:
    hits = []
    for group, rxs in _MRX.items():
        for rx in rxs:
            if rx.search(text):
                hits.append(rx.pattern)
    exp = sum(1 for rx in _MRX["experience"] if rx.search(text))
    return len(hits) + 2 * min(exp, 2), hits


def export(cfg: Config, store: Store, predict=None) -> None:
    """Write every CSV. `predict(list_of_item_dicts) -> (grades, severities or None)`: the learner's predictions
    on the judge's scale; when given, unjudged strong nuggets join diamonds.csv as predicted rows (v12)."""
    con = store.con
    out = cfg.export_dir
    key = secret_key(cfg).replace("'", "")
    con.execute(f"CREATE OR REPLACE TEMP MACRO pseudo(a) AS 'u_' || left(sha256('{key}' || lower(a)), 12)")
    con.execute(f"CREATE OR REPLACE TEMP MACRO itemkey(k, i) AS 'i_' || left(sha256('{key}' || k || i), 12)")
    con.execute("CREATE OR REPLACE TEMP MACRO scrub(col) AS " + SCRUB_SQL.format(col="col").replace("{{", "{").replace("}}", "}"))

    authors = qualifying_authors(cfg, store)
    con.execute("CREATE OR REPLACE TEMP TABLE _lab AS SELECT unnest(?::VARCHAR[]) AS author", [authors or ["__none__"]])
    subs = cfg.seed_subs()
    con.execute("CREATE OR REPLACE TEMP TABLE _sg (name VARCHAR, grp VARCHAR)")
    for g, names in subs.items():
        for n in names:
            con.execute("INSERT INTO _sg VALUES (lower(?), ?)", [n, g])
    log(f"[export] {len(authors):,} labelled users")

    # ---- per-user summary
    con.execute("""
    CREATE OR REPLACE TEMP TABLE _users AS
    WITH d AS (SELECT * FROM disclosures WHERE author IN (SELECT author FROM _lab)),
    first_d AS (SELECT author, min(created_utc) AS first_disc FROM d GROUP BY 1),
    latest AS (
      SELECT author, arg_max(grp, created_utc) AS latest_group, arg_max(category, created_utc) AS latest_category
      FROM d WHERE confidence IN ('high', 'medium') GROUP BY 1),
    cats AS (
      SELECT author, string_agg(category || ':' || n, '; ' ORDER BY n DESC) AS categories,
             string_agg(DISTINCT grp, '; ') AS groups_ever
      FROM (SELECT author, category, any_value(grp) AS grp, count(*) AS n FROM d GROUP BY 1, 2) GROUP BY 1),
    conf AS (
      SELECT author,
             count(DISTINCT id) FILTER (WHERE confidence = 'high') AS n_high,
             count(DISTINCT id) FILTER (WHERE confidence = 'medium') AS n_medium,
             count(DISTINCT id) FILTER (WHERE confidence = 'low') AS n_low
      FROM d GROUP BY 1),
    it AS (
      SELECT i.author, count(*) AS n_items,
             count(*) FILTER (WHERE sg.name IS NOT NULL) AS n_items_seed,
             min(created_utc) AS first_item, max(created_utc) AS last_item,
             string_agg(DISTINCT sg.grp, '; ') AS seed_groups
      FROM items i LEFT JOIN _sg sg ON lower(i.subreddit) = sg.name
      WHERE i.author IN (SELECT author FROM _lab) GROUP BY 1),
    tp AS (SELECT author, count(*) AS n_third_party FROM third_party GROUP BY 1)
    SELECT l.author, pseudo(l.author) AS pseudo_id, latest.latest_group, latest.latest_category,
           cats.groups_ever, cats.categories, conf.n_high, conf.n_medium, conf.n_low,
           to_timestamp(first_d.first_disc)::DATE AS first_disclosure_date, first_d.first_disc,
           it.n_items, it.n_items_seed, to_timestamp(it.first_item)::DATE AS first_item_date,
           to_timestamp(it.last_item)::DATE AS last_item_date, it.seed_groups,
           coalesce(tp.n_third_party, 0) AS n_third_party_mentions,
           l.author IN (SELECT author FROM targets) AS history_targeted
    FROM _lab l
    LEFT JOIN first_d USING (author) LEFT JOIN latest USING (author) LEFT JOIN cats USING (author)
    LEFT JOIN conf USING (author) LEFT JOIN it USING (author) LEFT JOIN tp USING (author)
    WHERE l.author <> '__none__'
    """)
    con.execute(f"COPY (SELECT * EXCLUDE (author, first_disc) FROM _users ORDER BY pseudo_id) "
                f"TO '{_q(out / 'users.csv')}' (HEADER, DELIMITER ',')")

    # ---- longitudinal timeline (detector input)
    con.execute(f"""
    COPY (
      SELECT u.pseudo_id, itemkey(i.kind, i.id) AS item_key, i.kind,
             i.created_utc, to_timestamp(i.created_utc) AS created_at, i.subreddit,
             scrub(CASE WHEN i.kind = 'post'
                        THEN coalesce(i.title, '') || CASE WHEN i.body IS NULL OR i.body IN ('[removed]', '[deleted]', '')
                                                          THEN '' ELSE chr(10) || chr(10) || i.body END
                        ELSE i.body END) AS text,
             i.score, sg.grp AS seed_group,
             round((i.created_utc - u.first_disc) / 86400.0, 1) AS days_from_first_disclosure,
             EXISTS (SELECT 1 FROM disclosures d WHERE d.kind = i.kind AND d.id = i.id) AS has_disclosure
      FROM items i JOIN _users u ON i.author = u.author
      LEFT JOIN _sg sg ON lower(i.subreddit) = sg.name
      ORDER BY u.pseudo_id, i.created_utc
    ) TO '{_q(out / 'timeline.parquet')}' (FORMAT parquet, COMPRESSION zstd)""")

    # ---- disclosures + hand-validation sample
    con.execute(f"""
    COPY (SELECT pseudo(author) AS pseudo_id, itemkey(kind, id) AS item_key,
                 to_timestamp(created_utc)::DATE AS date, subreddit, category, grp AS "group",
                 confidence, pattern, scrub(sentence) AS sentence
          FROM disclosures ORDER BY pseudo_id, created_utc)
    TO '{_q(out / 'disclosures.csv')}' (HEADER, DELIMITER ',')""")
    n_rev = int(cfg.get("export.review_sample_size", 200))
    con.execute(f"""
    COPY (SELECT pseudo(author) AS pseudo_id, confidence, category, pattern, scrub(sentence) AS sentence,
                 '' AS "correct_first_person_dx (y/n)", '' AS notes
          FROM (SELECT *, row_number() OVER (PARTITION BY confidence ORDER BY sha256(id || 'rev')) AS rn
                FROM disclosures)
          WHERE rn <= {max(1, n_rev // 3)} ORDER BY confidence, rn)
    TO '{_q(out / 'review_sample.csv')}' (HEADER, DELIMITER ',')""")

    # ---- unlabelled test set: people in high-prevalence subs who never self-disclose
    test_subs = [s.lower() for s in subs.get("unlabelled_test", [])]
    if test_subs:
        con.execute(f"""
        COPY (SELECT pseudo(author) AS pseudo_id, itemkey(kind, id) AS item_key, kind, created_utc,
                     subreddit, scrub(coalesce(title, '') || chr(10) || coalesce(body, '')) AS text
              FROM items
              WHERE lower(subreddit) IN (SELECT unnest(?::VARCHAR[]))
                AND author NOT IN (SELECT author FROM disclosures)
              ORDER BY pseudo_id, created_utc)
        TO '{_q(out / 'unlabelled_test.parquet')}' (FORMAT parquet, COMPRESSION zstd)""", [test_subs])

    _sampling_summary(store, out)
    _nuggets(cfg, store, out, predict=predict)
    _quote_bank(cfg, store, out)
    _data_dictionary(out)
    log(f"  wrote {', '.join(sorted(p.name for p in out.iterdir()))} to {out}")


_U = re.compile(r"(^|[^A-Za-z0-9_])/?u/[A-Za-z0-9_\-]+")
_URL = re.compile(r"https?://[^\s)\]]+")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"\+?\d[\d \-]{7,}\d")


def scrub_py(t: str) -> str:
    t = _U.sub(r"\1u/[user]", t or "")
    t = _URL.sub("[link]", t)
    t = _EMAIL.sub("[email]", t)
    return _PHONE.sub("[number]", t)


def _nuggets(cfg: Config, store: Store, out: Path, predict=None) -> None:
    import csv
    import hashlib
    from .nuggets import dedupe, rank_items, short
    key = secret_key(cfg)
    grp = dict(store.con.execute(
        "SELECT author, arg_max(grp, created_utc) FROM disclosures WHERE confidence IN ('high','medium') "
        "GROUP BY 1").fetchall())
    ranked = dedupe(rank_items(store))
    tags = _tagger()
    header = ["rank", "label", "nugget_score", "pseudo_id", "self_disclosed_group", "subreddit", "date", "kind",
              "words", "upvotes", "vote_percentile", "hindsight_cues", "recovery_cues", "experience_cues",
              "found_via", "item_key", "keyword_topics", "text"]

    def row(i, d):
        import datetime as dt
        return [i, d["label"], d["score"],
                "u_" + hashlib.sha256((key + d["author"].lower()).encode()).hexdigest()[:12],
                grp.get(d["author"], ""), d["subreddit"],
                dt.datetime.fromtimestamp(d["created_utc"], dt.timezone.utc).date().isoformat(), d["kind"],
                d["words"], d["votes"], d["vote_pct"], short(d["hindsight"]), short(d["recovery"]),
                len(d["experience"]), d.get("source", ""),
                "i_" + hashlib.sha256((key + d["kind"] + d["id"]).encode()).hexdigest()[:12],
                tags(d), scrub_py(d["text"])]

    nug = [d for d in ranked if d["label"] == "nugget" or (not d["label"] and d["hindsight"] and d["words"] > 300)]
    dust = [d for d in ranked if d["label"] == "gold dust"]
    # short, dense accounts (40-300 words), ranked without the length bonus so they aren't buried
    short_n = sorted((d for d in ranked if 40 <= d["words"] <= 300 and d["label"] not in ("gold dust", "family")
                      and (d["label"].startswith("nugget") or d["core"] >= 1.8)), key=lambda d: -d["core"])
    # family and partners' accounts of someone else's episode, ranked by their own score
    fam = sorted((d for d in ranked if d["label"] == "family"), key=lambda d: -d.get("family_pre", 0))
    for name, rows in (("nuggets.csv", nug), ("gold_dust.csv", dust), ("short_nuggets.csv", short_n)):
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(row(i, d) for i, d in enumerate(rows, 1))
    with open(out / "family.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, d in enumerate(fam, 1):
            r = row(i, d)
            r[2] = d.get("family_pre", 0.0)                 # nugget_score column: the family-account score
            r[11] = short(d.get("family_cues", []))         # hindsight_cues column: the family cues
            w.writerow(r)
    _diamonds(cfg, store, out, ranked, grp, key, tags, predict=predict)
    _topic_summary(out, {"nuggets": [d for d in nug if d["label"] == "nugget"], "short_nuggets": short_n,
                         "gold_dust": dust, "family": fam}, tags, store)
    log(f"  nuggets: {sum(1 for d in nug if d['label'] == 'nugget'):,} strong + "
        f"{sum(1 for d in nug if not d['label']):,} partial; short nuggets: {len(short_n):,}; gold dust: {len(dust):,}; "
        f"family accounts: {len(fam):,}")


_TAG_CACHE: dict = {}


def _tagger():
    """Keyword topics for an exported account, cached by item across checkpoints (the text never changes)."""
    from .topics import join, keyword_topics

    def tags(d) -> str:
        k = (d["kind"], d["id"])
        if k not in _TAG_CACHE:
            if len(_TAG_CACHE) > 200_000:
                _TAG_CACHE.clear()
            _TAG_CACHE[k] = join(keyword_topics(d.get("text", "")))
        return _TAG_CACHE[k]
    return tags


def _topic_summary(out: Path, groups: dict, tags, store: Store) -> None:
    """topic_summary.csv: how many accounts in each category carry each topic (keyword tags), plus Gemini's tags."""
    import csv
    from .topics import TOPICS
    counts = {name: {} for name in groups}
    for name, rows in groups.items():
        for d in rows:
            for t in filter(None, tags(d).split(",")):
                counts[name][t] = counts[name].get(t, 0) + 1
    gem: dict = {}
    for (tp,) in store.con.execute("SELECT topics FROM judgments WHERE topics IS NOT NULL AND topics <> ''").fetchall():
        for t in filter(None, tp.split(",")):
            gem[t] = gem.get(t, 0) + 1
    with open(out / "topic_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic", "label"] + list(groups) + ["judged_by_gemini"])
        w.writerow(["(all)", "accounts in the category"] + [len(groups[n]) for n in groups] + [sum(gem.values()) and
                   store.con.execute("SELECT count(*) FROM judgments").fetchone()[0]])
        for slug, label, _, _ in TOPICS:
            w.writerow([slug, label] + [counts[n].get(slug, 0) for n in groups] + [gem.get(slug, 0)])


PRED_CAP = 20000      # most predicted (ungraded) rows added to diamonds.csv


def _diamonds(cfg: Config, store: Store, out: Path, ranked: list[dict], grp: dict, key: str, tags=None,
              predict=None) -> None:
    """Diamonds: judged by the language model when available (9-10 = diamond, 8 = near-diamond),
    otherwise the strictest heuristic shortlist. With `predict` (v12), every unjudged strong nugget follows the
    judged rows, tiered by the learner's predicted grade: 'predicted diamond (not graded)' and so on."""
    import csv
    import datetime as dt
    import hashlib
    from .nuggets import short
    two_stage = store.get_state("judge:two_stage") == "1"
    judged = {(k, i): (sc, o, ins, ph, ar, note, st or "", stage or "", model or "", tp or "", ps, pm or "", sv)
              for k, i, sc, o, ins, ph, ar, note, st, stage, model, tp, ps, pm, sv in store.con.execute(
                  "SELECT kind, id, score, onset, insight, phenomenology, articulacy, note, stance, stage, model, topics, "
                  "prev_score, prev_model, severity FROM judgments").fetchall()}
    by_key = {(d["kind"], d["id"]): d for d in ranked}
    rows = []
    if judged:
        for k, j in judged.items():
            d = by_key.get(k)
            if d is None:
                continue
            tier = "diamond" if j[0] >= 9 else "near-diamond" if j[0] >= 8 else "judged"
            if tier != "judged" and two_stage and j[7] == "screen":
                tier += " (awaiting check)"      # screened by the fast model; the strongest model hasn't re-graded it yet
            rows.append((tier, j, d))
        rows.sort(key=lambda t: (-t[1][0], -(t[1][12] or 0), -(t[1][1] + t[1][2] + t[1][3] + t[1][4]),
                                 -t[2]["diamond_pre"]))
    else:
        cands = [d for d in ranked if d["label"] == "nugget" and len(d.get("onset", [])) >= 2
                 and len(d.get("insight", [])) >= 2 and d.get("n_hindsight", 0) >= 2 and d["words"] >= 300]
        cands.sort(key=lambda d: -d["diamond_pre"])
        if predict is None:
            rows = [("diamond (unjudged shortlist)", (None,) * 13, d) for d in cands[:100]]
    preds: dict = {}
    if predict is not None:
        pool = [d for d in ranked if d["label"] == "nugget" and (d["kind"], d["id"]) not in judged]
        try:
            grades, sevs = predict(pool) if pool else ([], None)
            prow = []
            for i, (d, g) in enumerate(zip(pool, grades)):
                sv = None if sevs is None else sevs[i]
                preds[(d["kind"], d["id"])] = (round(float(g), 1), None if sv is None else round(float(sv), 1))
                t = ("predicted diamond (not graded)" if g >= 9 else "predicted near-diamond (not graded)" if g >= 8
                     else "predicted (not graded)")
                prow.append((t, (None,) * 13, d))
            prow.sort(key=lambda t: -preds[(t[2]["kind"], t[2]["id"])][0])
            rows += prow[:PRED_CAP]
        except Exception as e:  # noqa: BLE001 — predictions are an extra
            log(f"  predicted diamonds skipped ({str(e)[:80]})")
    header = ["rank", "tier", "judge_score", "stance", "severity", "onset", "insight", "phenomenology", "articulacy",
              "judge_note",
              "judged_by", "diamond_prescore", "pseudo_id", "self_disclosed_group", "subreddit", "date", "kind",
              "words", "found_via", "onset_cues", "insight_cues", "item_key", "topics", "keyword_topics",
              "earlier_score", "earlier_judge", "predicted_grade", "predicted_severity", "text"]
    tags = tags or _tagger()
    with open(out / "diamonds.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (tier, j, d) in enumerate(rows, 1):
            w.writerow([i, tier, j[0], j[6], "" if j[12] is None else j[12], j[1], j[2], j[3], j[4], j[5], j[8],
                        d["diamond_pre"],
                        "u_" + hashlib.sha256((key + d["author"].lower()).encode()).hexdigest()[:12],
                        grp.get(d["author"], ""), d["subreddit"],
                        dt.datetime.fromtimestamp(d["created_utc"], dt.timezone.utc).date().isoformat(), d["kind"],
                        d["words"], d.get("source", ""), short(d.get("onset", [])), short(d.get("insight", [])),
                        "i_" + hashlib.sha256((key + d["kind"] + d["id"]).encode()).hexdigest()[:12],
                        j[9] or "", tags(d), "" if j[10] is None else j[10], j[11] or "",
                        *(("", "") if (d["kind"], d["id"]) not in preds else
                          ("" if v is None else v for v in preds[(d["kind"], d["id"])])),
                        scrub_py(d["text"])])
    n_d = sum(1 for t, _, _ in rows if t.startswith("diamond"))
    n_p = sum(1 for t, _, _ in rows if t.startswith("predicted diamond"))
    log(f"  diamonds: {n_d:,} ({'judged' if judged else 'heuristic shortlist'}); {len(judged):,} posts judged"
        + (f"; {n_p:,} predicted diamonds among {len(preds):,} ungraded strong nuggets" if preds else ""))


def _sampling_summary(store: Store, out: Path) -> None:
    con = store.con
    if not con.execute("SELECT count(*) FROM streams").fetchall()[0][0]:
        return
    con.execute(f"""
    COPY (
      WITH w AS (SELECT subreddit, kind, count(*) AS windows_done,
                        min(year) AS first_year, max(year) AS last_year
                 FROM windows GROUP BY 1, 2),
           it AS (SELECT lower(subreddit) AS sub, kind, count(*) AS items_sampled
                  FROM items WHERE source = 'seed:sample' GROUP BY 1, 2),
           d AS (SELECT lower(subreddit) AS sub, kind, count(DISTINCT author) AS users_disclosing_here
                 FROM disclosures GROUP BY 1, 2)
      SELECT s.subreddit, s.seed_group, s.kind, s.archive_total, s.windows_planned,
             coalesce(w.windows_done, 0) AS windows_done, coalesce(it.items_sampled, 0) AS items_sampled,
             round(100.0 * coalesce(it.items_sampled, 0) / nullif(s.archive_total, 0), 2) AS pct_of_archive,
             w.first_year, w.last_year, coalesce(d.users_disclosing_here, 0) AS users_disclosing_here
      FROM streams s
      LEFT JOIN w ON w.subreddit = s.subreddit AND w.kind = s.kind
      LEFT JOIN d ON d.sub = lower(s.subreddit) AND d.kind = s.kind
      LEFT JOIN it ON it.sub = lower(s.subreddit) AND it.kind = s.kind
      ORDER BY s.seed_group, s.archive_total DESC
    ) TO '{_q(out / 'sampling_summary.csv')}' (HEADER, DELIMITER ',')""")
    con.execute(f"""
    COPY (SELECT subreddit, kind, year, round(est_items) AS est_items_in_archive
          FROM volume_est ORDER BY subreddit, kind, year)
    TO '{_q(out / 'volume_by_year.csv')}' (HEADER, DELIMITER ',')""")


def _quote_bank(cfg: Config, store: Store, out: Path) -> None:
    per = int(cfg.get("export.quote_bank_per_group", 40))
    lo, hi = int(cfg.get("export.min_quote_chars", 150)), int(cfg.get("export.max_quote_chars", 900))
    rows = store.con.execute(f"""
        SELECT u.pseudo_id, coalesce(u.latest_group, 'unknown'), i.subreddit,
               to_timestamp(i.created_utc)::DATE,
               scrub(trim(coalesce(i.title || ' — ', '') || coalesce(i.body, ''))) AS text
        FROM items i JOIN _users u ON i.author = u.author
        WHERE lower(i.subreddit) IN (SELECT name FROM _sg)
          AND length(coalesce(i.title, '') || coalesce(i.body, '')) BETWEEN {lo} AND {hi * 3}
          AND coalesce(i.body, '') NOT IN ('[removed]', '[deleted]')""").fetchall()
    best: dict[str, list] = defaultdict(list)
    for pid, grp, sub, date, text in rows:
        score, hits = _score(text)
        if score >= 3:
            best[grp].append((score, pid, sub, date, text, hits))
    lines = [
        "# Quote bank — first-person accounts",
        "",
        "> **Private working file.** Usernames are pseudonymised but verbatim text is searchable",
        "> back to its author. Paraphrase or composite before using anything in teaching slides,",
        "> publications or the animation, and get ethics approval before publishing research from it.",
        "",
        "Selected automatically from seed-subreddit posts by users with a first-person diagnosis",
        "disclosure, ranked by density of experiential language (voices, paranoia, mania, \"I felt…\").",
        "Grouped by each user's most recent disclosed diagnosis group.",
        "",
    ]
    csv_rows: list[list] = []
    for grp in sorted(best):
        picked, used = [], set()
        for item in sorted(best[grp], key=lambda t: -t[0]):
            if item[1] in used:
                continue
            used.add(item[1]); picked.append(item)
            if len(picked) >= per:
                break
        lines += [f"## {grp} ({len(picked)})", ""]
        for score, pid, sub, date, text, _ in picked:
            t = re.sub(r"\s+", " ", text).strip()
            if len(t) > hi:
                t = t[:hi].rsplit(" ", 1)[0] + " …"
            lines += [f"**{pid}** · r/{sub} · {date} · score {score}", "", f"> {t}", ""]
            csv_rows.append([grp, pid, sub, str(date), score, t])
    (out / "quote_bank.md").write_text("\n".join(lines), encoding="utf-8")
    import csv
    with open(out / "quote_bank.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "pseudo_id", "subreddit", "date", "experiential_score", "text"])
        w.writerows(csv_rows)


def _data_dictionary(out: Path) -> None:
    (out / "README_exports.md").write_text("""# Export files

All files use pseudonymous ids (`pseudo_id`, `item_key`) derived from a secret key in
`_private/secret.key`. Raw usernames and Reddit ids exist only in `_private/corpus.duckdb`.
Keep `_private/` off cloud sync and out of git.

| File | What it is |
|---|---|
| users.csv | One row per labelled user: diagnosis groups disclosed, latest group, confidence counts, first disclosure date, item counts, third-party (carer-type) mentions |
| timeline.parquet | Every collected item for labelled users, time-ordered, with `days_from_first_disclosure` — the within-person series for the detector |
| disclosures.csv | Every first-person disclosure sentence the labeller matched |
| review_sample.csv | Random sample of disclosures, stratified by confidence. Mark y/n to estimate labeller precision before trusting the labels |
| unlabelled_test.parquet | Posts from the unlabelled_test subreddits by people who never self-disclosed — a held-out test set, not training data |
| quote_bank.md | Experiential first-person passages for teaching. Paraphrase before use |
| diamonds.csv, nuggets.csv, short_nuggets.csv, gold_dust.csv, family.csv | The graded accounts. `topics` is the grader's tags (judged posts only); `keyword_topics` is the keyword rules' tags (every account). In diamonds.csv, `severity` (0-3) is how severe the episode was (v11 brief), and `earlier_score` / `earlier_judge` keep the grade an earlier model gave before Claude re-graded it |
| topic_summary.csv | How many accounts in each category carry each topic, plus how often Gemini used each tag |

Groups: `sz_spectrum` (schizophrenia, schizoaffective, schizophreniform, delusional disorder,
psychotic disorder), `bipolar` (I, II, unspecified), `other_psychosis` (substance-induced,
postpartum), `psychosis_state` ("I had a psychotic episode" — a state, not a diagnosis).
""", encoding="utf-8")
