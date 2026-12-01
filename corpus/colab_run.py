"""One-call proof-of-concept run for Google Colab: sample -> label -> histories -> label -> export -> Drive/Sheets."""
from __future__ import annotations

import datetime as dt
import time
import traceback
from pathlib import Path

import yaml

from . import pipeline
from .config import Config
from .export import export
from .gexport import StatusFile, make_folder, push, upload
from .nuggets import Harvester
from .sampler import Sampler
from .store import Store

DEFAULTS = {
    "DRIVE_FOLDER_ID": "",
    "TIME_BUDGET_MINUTES": 55,
    "SEED_WINDOWS": 300,
    "MAX_USERS": 60,
    "NUGGET_THREADS": 40,
    "KEYWORD_SEARCH": True,
    "MAX_ITEMS_PER_USER": 300,
    "START": "2008-01",
    "END": "2026-11",
    "LABELLED_SUBS": "schizophrenia, Schizoaffective, psychosis, bipolar, BipolarReddit, bipolar2",
    "TEST_SUBS": "Gangstalking, TargetedIndividuals",
    "API_DELAY_SECONDS": 1.0,
    "SAVE_PRIVATE_DB": False,
    "TIMEZONE": "Australia/Brisbane",
}


def _subs(s: str) -> list[str]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if x.lower().startswith("r/"):
            x = x[2:]
        if x:
            out.append(x)
    return out


def _scrub(text: str) -> str:
    """Drop anything that looks like request parameters (which can contain usernames)."""
    import re
    text = re.sub(r"\{[^{}]*\}", "{…}", str(text))
    return re.sub(r"(author[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9_\-]+", r"\1[user]", text)


def _now(tz: str) -> dt.datetime:
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo(tz))
    except Exception:  # noqa: BLE001
        return dt.datetime.now()


def run_poc(settings: dict, drive, gc, workdir: str | Path = "/content/psychosis_runs", api=None,
            reserve_minutes: float = 6.0) -> dict:
    st = {**DEFAULTS, **(settings or {})}
    if not st["DRIVE_FOLDER_ID"]:
        raise ValueError("DRIVE_FOLDER_ID is empty")
    try:   # timestamps in logs and status.txt in the user's local time
        import os
        os.environ["TZ"] = st["TIMEZONE"]
        time.tzset()
    except Exception:  # noqa: BLE001
        pass
    started = _now(st["TIMEZONE"])
    run_name = "run_" + started.strftime("%Y-%m-%d_%H%M")
    wd = Path(workdir) / run_name
    wd.mkdir(parents=True, exist_ok=True)

    raw = yaml.safe_load((Path(__file__).resolve().parent / "default_config.yaml").read_text(encoding="utf-8"))
    raw["output_dir"] = str(wd / "data")
    raw["seed_subreddits"] = {"labelled": _subs(st["LABELLED_SUBS"]), "unlabelled_test": _subs(st["TEST_SUBS"])}
    raw["date_range"] = {"start": st["START"], "end": st["END"]}
    raw["histories"].update({"max_authors": int(st["MAX_USERS"]),
                             "max_items_per_author": int(st["MAX_ITEMS_PER_USER"])})
    raw["api"].update({"delay_seconds": float(st["API_DELAY_SECONDS"]), "max_retries": 5})
    cfg_path = wd / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = Config.load(cfg_path)
    log_path = wd / "run_log.txt"
    pipeline.set_log_file(log_path)
    log = pipeline.log

    folder_id, folder_url = make_folder(drive, run_name, st["DRIVE_FOLDER_ID"])
    status = StatusFile(drive, folder_id, wd / "status.txt")
    budget = float(st["TIME_BUDGET_MINUTES"]) * 60
    t0 = time.monotonic()
    usable = max(60.0, budget - reserve_minutes * 60)
    seed_deadline = t0 + 0.32 * usable
    nugget_deadline = t0 + 0.55 * usable
    hist_deadline = t0 + usable
    status.update(f"Started {run_name}. Time budget {st['TIME_BUDGET_MINUTES']} min. Run folder: {folder_url}")
    log(f"Run folder in Drive: {folder_url}")

    store = Store(cfg.db_path)
    api = api or pipeline.make_api(cfg)
    error = None
    try:
        status.update("Stage 1/5: sampling the seed subreddits across their history")
        sampler = Sampler(cfg, store, api, total_windows=int(st["SEED_WINDOWS"]), log=log)
        sampler.plan()
        sampler.run(seed_deadline)
        status.update(f"  sampled {store.count_items():,} posts/comments")
        if int(st["NUGGET_THREADS"]) > 0:
            status.update("Stage 2/5: harvesting ask-threads and hindsight accounts")
            Harvester(cfg, store, api, max_threads=int(st["NUGGET_THREADS"]),
                      keyword_search=bool(st["KEYWORD_SEARCH"]), log=log).run(nugget_deadline)
            status.update(f"  corpus now {store.count_items():,} items")
        status.update("Stage 3/5: finding first-person diagnosis statements")
        pipeline.label(cfg, store)
        n_lab = len(pipeline.qualifying_authors(cfg, store))
        status.update(f"  {n_lab:,} users qualify as self-disclosed")
        status.update("Stage 4/5: pulling labelled users' wider Reddit histories")
        pipeline.histories(cfg, store, "api", int(st["MAX_USERS"]), deadline=hist_deadline,
                           stratify=True, api=api)
        pipeline.label(cfg, store)
        status.update(f"  corpus now {store.count_items():,} items")
    except Exception as e:  # noqa: BLE001
        error = _scrub(f"{e.__class__.__name__}: {e}")
        log("ERROR: " + error + "\n" + _scrub(traceback.format_exc()))
        status.update(f"ERROR during collection ({error}). Exporting whatever was collected.")

    status.update("Stage 5/5: scoring nuggets and exporting to Google Sheets and Drive")
    export(cfg, store)
    elapsed = (time.monotonic() - t0) / 60
    con = store.con
    n_items = store.count_items()
    n_users = len(pipeline.qualifying_authors(cfg, store))
    groups = con.execute(
        "SELECT grp, count(DISTINCT author) FROM disclosures WHERE author IN (SELECT unnest(?::VARCHAR[])) "
        "GROUP BY 1 ORDER BY 2 DESC", [pipeline.qualifying_authors(cfg, store) or ["__none__"]]).fetchall()
    n_hist = con.execute("SELECT count(*) FROM targets").fetchall()[0][0]
    readme = [
        "Psychosis / bipolar first-person Reddit corpus — proof of concept",
        f"Run {run_name} · {elapsed:.0f} min · {api.requests:,} requests to the Arctic Shift archive",
        f"Collected {n_items:,} posts/comments · {n_users:,} self-disclosed users "
        f"({', '.join(f'{g}: {n}' for g, n in groups) or 'none'}) · histories pulled for up to {n_hist} of them",
        "" if not error else f"NOTE: collection stopped early with an error ({error}); results are partial.",
        "",
        "HOW THE SAMPLE WAS DRAWN",
        "Each subreddit got a share of sampling windows in proportion to its size in the archive (sampling_summary tab). "
        "Within a subreddit, one probe window per year estimated posting volume (volume_by_year tab), and the rest "
        "were spread across years in proportion to that volume. A window is up to 100 consecutive posts or comments "
        "from a random moment, so comments in one window cluster by thread.",
        "",
        "WHO COUNTS AS LABELLED",
        "Only people who say in their own words they've been diagnosed: at least one explicit statement "
        "(\"I was diagnosed with…\") or at least two \"I have X\" / \"my X\" statements. Posting in a subreddit never "
        "labels anyone. Carers (\"my son has…\"), questions, hedges, negations and misdiagnoses are excluded.",
        f"Histories: up to {st['MAX_USERS']} labelled users, alternating between diagnosis groups, "
        f"up to {st['MAX_ITEMS_PER_USER']} posts and {st['MAX_ITEMS_PER_USER']} comments each.",
        "",
        "NUGGETS AND GOLD DUST",
        "nuggets ranks posts and comments written with hindsight: \"looking back\", \"at the time I genuinely believed\", "
        "\"it felt completely real\", recovery markers, plus lived detail (voices, beliefs, mania), length, and votes as a "
        "percentile within subreddit and year. Labels: nugget = at least two hindsight cues, or one plus a recovery cue. "
        "gold_dust = written from inside an active episode (present-tense conviction, no hindsight). The harvest stage "
        "also pulled full comment threads from posts asking people to describe their psychosis or mania. Scores are a "
        "ranking aid, not a judgement: read the top rows.",
        "",
        "TABS",
        "users — one row per labelled user · timeline — their posts in time order with days from first disclosure · "
        "disclosures — every matched statement · review_sample — mark y/n to measure labeller precision · "
        "quote_bank — experiential passages for teaching (paraphrase before use).",
        "",
        "PRIVACY",
        "Usernames and post ids are replaced with keyed hashes. Verbatim text is still searchable back to its "
        "author — paraphrase before showing anyone, and get ethics committee approval before publishing.",
    ]
    status.update("  writing Sheet tabs and uploading files")
    store.close()
    links = push(cfg.export_dir, folder_id, folder_url, f"Psychosis corpus PoC — {run_name}", drive, gc,
                 readme, extra_files=[log_path, cfg_path], log=log)
    if st["SAVE_PRIVATE_DB"]:
        pid, _ = make_folder(drive, "_private (raw usernames — do not share)", folder_id)
        upload(drive, cfg.db_path, pid)
        log("  uploaded private database")
    status.update(f"DONE in {(time.monotonic() - t0) / 60:.0f} min. Sheet: {links['sheet']}")
    pipeline.set_log_file(None)
    links["run_name"] = run_name
    links["error"] = error
    return links
