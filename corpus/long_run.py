"""Multi-hour, quality-first run for Colab (v8 engine; v10 grader). Saves to Drive every few minutes and resumes.

v10: grading moves from Colab's Gemini to Claude Haiku through the user's own Anthropic API key (Colab secret
ANTHROPIC_API_KEY), tuned on Brendan's blind grades (gold_grades.json) and capped at MAX_SPEND_USD. Everything Gemini
graded is re-graded so the corpus sits on one scale, and the best unjudged candidates go in bulk through the Message
Batches API. Collection stops early once it runs dry (STOP_WHEN_DRY strong nuggets per 10,000 new posts).

v8 replaces v7's fixed phases with a self-tuning engine (see lanes.py):
  - one loop that keeps choosing the most productive route to new accounts (ask-threads, writer histories,
    reply threads, random post/comment windows, title search), measured as it goes
  - Gemini judging runs continuously alongside the downloads, guided by a learner trained on its own scores
  - the last few minutes are judging only, then the final export and Google Sheet
RESUME "auto" (the default) continues the most recent run if it never reached DONE — including v7 runs.

v12: free grading. GRADER "free (learned)" calls no language model at all: the learner trains on the grades already
in the database (Claude's, from earlier sessions) and predicts a grade and severity for every ungraded strong nugget;
these join diamonds.csv as "predicted ..." rows, clearly marked. GRADE_TOP_SHARE (0-1) is the hybrid: Claude grades
only the learner's top share of candidates (0.2 caught about 95% of Haiku's diamonds in cross-validation).
"""
from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path

from . import pipeline
from .colab_run import DEFAULTS as POC_DEFAULTS, _now, _scrub, _subs, run_poc
from .config import Config
from .export import export
from .gexport import (PRIVATE_NAME, StatusFile, download_file, find_resumable, list_children, make_folder,
                      open_or_create_sheet, progress_sheet, push, sheet_url, sync_folder, upload)
from .browser_export import export_browser
from .judge import Judge
from .lanes import Engine
from .nuggets import Harvester
from .store import Store

LONG_DEFAULTS = {
    **POC_DEFAULTS,
    "RUN_HOURS": 8.0,
    "MODE": "quality first",
    "RESUME": "auto",
    "CHECKPOINT_MINUTES": 15,
    "EXTRA_ASK_SUBS": "AskReddit, NoStupidQuestions, TooAfraidToAsk, AskMen, AskWomen, AskOldPeople, AskUK",
    "HIDDEN_GEM_SHARE": 0.3,           # v13: share of collecting time spent hunting outside the mental-health subs
    "HUNT_SUBS": "",                   # v13: extra off-topic subreddits to hunt in (comma-separated), searched first
    "FAMILY_SUBS": "SchizoFamilies, BipolarSOs, family_of_bipolar",
    "MAX_ITEMS_PER_USER": 500,
    "USE_AI_JUDGE": True,
    "GRADER": "claude haiku",          # "claude haiku" (your API key) · "free (learned)" (v12, no LLM) · "colab gemini" · "none"
    "GRADE_TOP_SHARE": 1.0,            # v12 hybrid: Claude grades only the learner's top share of candidates (1 = all)
    "CLAUDE_MODEL": "claude-haiku-5-5",
    "MAX_SPEND_USD": 5.0,              # hard cap on Claude spending across all sessions of this run
    "TUNE_GRADER": "auto",             # auto: tune when your grades change · always · never
    "BULK_GRADE_LIMIT": 25000,         # most posts sent in bulk per session (re-grades first, then best candidates)
    "REGRADE_OLD": True,               # re-grade everything Gemini graded, so the whole corpus is on one scale
    "STOP_WHEN_DRY": 30,               # stop collecting when strong nuggets per 10k new posts fall below this; 0 = off
    "USE_PRO_CONFIRM": False,
    "JUDGE_WORKERS": 3,
    "SAVE_RESUME_DB": True,
    "SHEET_EVERY_MINUTES": 60,
    "SAVE_PRIVATE_DB": False,
}
VERSION = "v13"
FINAL_JUDGING_SHARE = 0.05        # last 5% of the run (at most 25 min): judging only


def resume_mode(v) -> str:
    if isinstance(v, bool):
        return "resume latest" if v else "new run"
    s = str(v or "").strip().lower()
    if s.startswith("auto") or not s:
        return "auto"
    if "new" in s or s in ("false", "no", "0"):
        return "new run"
    return "resume latest"


def pick_resume(drive, parent_id: str, mode: str) -> dict | None:
    if mode == "new run":
        return None
    try:
        r = find_resumable(drive, parent_id, with_status=True)
    except Exception as e:  # noqa: BLE001 — can't list the folder: start a fresh run rather than fail
        print(f"(couldn't look for a run to resume: {_scrub(str(e))[:80]}; starting a new one)")
        return None
    if r is None or (mode == "auto" and r.get("finished")):
        return None
    return r


def run_long(settings: dict, drive, gc, workdir: str | Path = "/content/psychosis_runs", api=None,
             judge: Judge | None = None) -> dict:
    st = {**LONG_DEFAULTS, **(settings or {})}
    hours = max(0.25, float(st["RUN_HOURS"]))
    if str(st["MODE"]).lower().startswith("bal"):
        st.update(TIME_BUDGET_MINUTES=hours * 60, SEED_WINDOWS=int(320 * hours),
                  MAX_USERS=int(60 * hours), NUGGET_THREADS=int(400 * hours))
        return run_poc(st, drive, gc, workdir=workdir, api=api)
    if not st["DRIVE_FOLDER_ID"]:
        raise ValueError("DRIVE_FOLDER_ID is empty")
    import os
    try:
        os.environ["TZ"] = st["TIMEZONE"]
        time.tzset()
    except Exception:  # noqa: BLE001
        pass

    # ---- new run, or continue the most recent one that saved a database
    resume = pick_resume(drive, st["DRIVE_FOLDER_ID"], resume_mode(st["RESUME"]))
    run_name = resume["folder_name"] if resume else "longrun_" + _now(st["TIMEZONE"]).strftime("%Y-%m-%d_%H%M")
    wd = Path(workdir) / run_name
    wd.mkdir(parents=True, exist_ok=True)

    import yaml
    raw = yaml.safe_load((Path(__file__).resolve().parent / "default_config.yaml").read_text(encoding="utf-8"))
    raw["output_dir"] = str(wd / "data")
    raw["seed_subreddits"] = {"labelled": _subs(st["LABELLED_SUBS"]), "unlabelled_test": _subs(st["TEST_SUBS"])}
    raw["date_range"] = {"start": st["START"], "end": st["END"]}
    raw["histories"].update({"max_authors": None, "max_items_per_author": int(st["MAX_ITEMS_PER_USER"])})
    raw["api"].update({"delay_seconds": float(st["API_DELAY_SECONDS"]), "max_retries": 5})
    cfg_path = wd / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = Config.load(cfg_path)
    log_path = wd / "run_log.txt"
    pipeline.set_log_file(log_path)
    log = pipeline.log

    status_file_id, old_lines = None, []
    if resume:
        folder_id, folder_url = resume["folder_id"], resume["folder_url"]
        private_id = resume["private_id"]
        download_file(drive, resume["db_id"], cfg.db_path)
        sf = list_children(drive, folder_id, "status.txt")
        status_file_id = sf[0]["id"] if sf else None
        if status_file_id:
            try:
                download_file(drive, status_file_id, wd / "status_prev.txt")
                old_lines = (wd / "status_prev.txt").read_text(encoding="utf-8").splitlines()
            except Exception:  # noqa: BLE001
                old_lines = []
        lg = list_children(drive, folder_id, "run_log.txt")
        if lg:
            try:
                download_file(drive, lg[0]["id"], log_path)       # keep one continuous log across sessions
            except Exception:  # noqa: BLE001
                pass
    else:
        folder_id, folder_url = make_folder(drive, run_name, st["DRIVE_FOLDER_ID"])
        private_id = None
    status = StatusFile(drive, folder_id, wd / "status.txt", file_id=status_file_id, lines=old_lines)
    store = Store(cfg.db_path)
    # keep pseudonyms stable across sessions: the hashing key travels with the (private) resume database
    key_file = cfg.private_dir / "secret.key"
    if store.get_state("secret_key"):
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(store.get_state("secret_key"), encoding="utf-8")
    else:
        store.set_state("secret_key", pipeline.secret_key(cfg))
    api = api or pipeline.make_api(cfg)
    grader = backlog = None
    free_mode = False
    if judge is None and st["USE_AI_JUDGE"]:
        g = str(st.get("GRADER", "claude")).lower()
        if g.startswith("free"):
            free_mode = True
            n_prev = store.con.execute("SELECT count(*) FROM judgments").fetchall()[0][0]
            if n_prev >= 300:
                status.update(f"Free grading: no language model this session. The learner trains on the {n_prev:,} "
                              "grades already made and predicts grades for everything else (marked 'predicted').")
            else:
                status.update(f"Free grading needs earlier grades to learn from (300+; this run has {n_prev:,}). "
                              "Diamonds will be a rough prediction until a session with the Claude grader adds more.")
        elif g.startswith("claude"):
            grader = make_claude_grader(st, store, drive, folder_id, wd, cfg, log, status)
            if grader is not None:
                from .claude_grader import Backlog, ClaudeJudge
                judge = ClaudeJudge(grader, log=log)
                backlog = Backlog(grader, store, log=log)
        elif g.startswith("colab") or g.startswith("gemini"):
            judge = Judge(log=log, use_confirm=bool(st["USE_PRO_CONFIRM"]))
    if judge is not None and not judge.available():
        log("diamond judge unavailable here; diamonds will be a heuristic shortlist")
        judge = None
    if judge is not None:
        store.set_state("judge:two_stage", "1" if judge.has_confirm else "0")

    t0 = time.monotonic()
    usable = hours * 3600 - 6 * 60
    judge_until = t0 + usable
    collect_until = judge_until - min(25 * 60, FINAL_JUDGING_SHARE * usable) if judge is not None else judge_until
    every = max(5.0, float(st["CHECKPOINT_MINUTES"])) * 60
    sheet_every = max(every, float(st["SHEET_EVERY_MINUTES"]) * 60)
    ck = {"last": time.monotonic(), "n": 0, "ids": {}, "db_id": resume["db_id"] if resume else None,
          "private_id": private_id, "busy": False, "sheet": None, "sheet_last": time.monotonic()}
    if resume:
        ck["ids"] = {f["name"]: f["id"] for f in list_children(drive, folder_id) if not f["name"].startswith("_private")}
    sheet_title = f"Psychosis corpus — {run_name}"
    engine: dict = {}

    def save_db() -> None:
        if not st["SAVE_RESUME_DB"]:
            return
        try:
            store.con.execute("CHECKPOINT")
            snap = wd / "snapshot" / "corpus.duckdb"
            snap.parent.mkdir(exist_ok=True)
            shutil.copyfile(cfg.db_path, snap)
            if ck["private_id"] is None:
                ck["private_id"], _ = make_folder(drive, PRIVATE_NAME, folder_id)
            if ck["db_id"]:
                upload(drive, snap, ck["private_id"], file_id=ck["db_id"])
            else:
                f = drive.files().create(body={"name": "corpus.duckdb", "parents": [ck["private_id"]]},
                                         media_body=_media(snap), fields="id", supportsAllDrives=True).execute()
                ck["db_id"] = f["id"]
        except Exception as e:  # noqa: BLE001
            log("resume-database save failed: " + _scrub(str(e)))

    def write_summary() -> None:
        eng = engine.get("e")
        if eng is None:
            return
        try:
            (cfg.export_dir / "run_summary.md").write_text("\n".join(eng.summary_lines()) + "\n", encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log("summary failed: " + _scrub(str(e)))

    def export_predict():
        """v12: the learner's predicted grade and severity for ungraded strong nuggets (None until it is trained)."""
        eng = engine.get("e")
        if eng is None or not eng.model.trained:
            return None

        def predict(ds):
            return eng.model.predict_grade(ds), eng.model.predict_severity(ds)
        return predict

    def write_browser() -> None:
        """Data for the corpus reader page: compact JSON shards beside the CSVs (uploaded with them)."""
        eng = engine.get("e")
        predict = None
        if eng is not None and eng.model.trained:
            from .nuggets import score_text

            def predict(texts):
                ds = []
                for t in texts:
                    d = score_text(t)
                    d["text"] = t
                    ds.append(d)
                return eng.model.predict_grade(ds)
        try:
            export_browser(cfg.export_dir, run_name, predict=predict, note=f"save at {time.strftime('%H:%M')}")
        except Exception as e:  # noqa: BLE001
            log("reader data failed: " + _scrub(str(e)))

    def counts() -> tuple[int, int, int]:
        n_nug = _count(cfg.export_dir / "nuggets.csv", "label", "nugget")
        n_dia = _count(cfg.export_dir / "diamonds.csv", "tier", "diamond", prefix=True)
        n_jud = store.con.execute("SELECT count(*) FROM judgments").fetchall()[0][0]
        return n_dia, n_nug, n_jud

    def refresh_sheet(force: bool = False) -> None:
        if not force and time.monotonic() - ck["sheet_last"] < sheet_every:
            return
        ck["sheet_last"] = time.monotonic()
        try:
            if ck["sheet"] is None:
                ck["sheet"] = open_or_create_sheet(gc, sheet_title, folder_id, store.get_state("sheet_id"))
                store.set_state("sheet_id", getattr(ck["sheet"], "id", ""))
                status.update(f"  live Sheet (diamonds so far, refreshed hourly): {sheet_url(ck['sheet'])}")
            n_dia, n_nug, n_jud = counts()
            eng = engine.get("e")
            lines = [sheet_title, f"IN PROGRESS — last refreshed {time.strftime('%H:%M')}. "
                                  f"{store.count_items():,} items · {n_dia:,} diamonds · {n_nug:,} strong nuggets · "
                                  f"{n_jud:,} posts judged.",
                     "This tab and the diamonds tab refresh every hour; every tab is written when the run finishes.",
                     f"Files in the run folder (refreshed every {every / 60:.0f} min): {folder_url}", ""]
            if eng is not None:
                lines += [ln for ln in eng.summary_lines() if ln.strip() and not ln.startswith("|---")]
            progress_sheet(ck["sheet"], lines, cfg.export_dir, log=log)
        except Exception as e:  # noqa: BLE001
            log("progress sheet failed: " + _scrub(str(e)))

    def checkpoint(force: bool = False) -> None:
        if ck["busy"] or (not force and time.monotonic() - ck["last"] < every):
            return
        ck["busy"] = True
        ck["last"] = time.monotonic()
        ck["n"] += 1
        ck["session_saves"] = ck.get("session_saves", 0) + 1
        try:
            eng = engine.get("e")
            if eng is not None:
                eng.service_judge()
            if grader is not None:
                store.set_state("claude:spent_usd", f"{grader.spent:.5f}")
            pipeline.label(cfg, store)
            export(cfg, store, predict=export_predict())
            write_summary()
            write_browser()
            sync_folder(drive, cfg.export_dir, folder_id, ck["ids"], extra=[log_path], log=log)
            save_db()
            n_dia, n_nug, n_jud = counts()
            extra = ""
            if eng is not None:
                extra = f" · {n_jud:,} judged ({eng.judge_rate():.0f}/h this session)"
                best = max(((l, s.yield_rate()) for l, s in eng.stats.items() if s.jobs and s.yield_rate() is not None),
                           key=lambda t: t[1], default=None)
                if best:
                    from .lanes import LANES
                    extra += f" · best route now: {LANES[best[0]]}"
                if eng.hunt is not None and eng.stats["hunt"].jobs:
                    extra += (f" · hunt: {eng.stats['hunt'].items:,} off-topic hits, "
                              f"{getattr(eng, 'disclosers_found', 0):,} hidden writers queued")
            if grader is not None:
                extra += f" · Claude US${grader.spent:.2f} of {grader.budget:.2f}"
                if backlog is not None and backlog.pending:
                    extra += f" · {sum(b['n'] for b in backlog.pending):,} posts in Claude batches"
            status.update(f"  save {ck['n']}: {store.count_items():,} items, {n_dia:,} diamonds, {n_nug:,} strong "
                          f"nuggets{extra}")
            dry_check(eng, store.count_items(), n_nug)
            refresh_sheet(force=ck["sheet"] is None and ck["session_saves"] == 1)
        except Exception as e:  # noqa: BLE001
            log("checkpoint failed: " + _scrub(str(e)))
        finally:
            ck["busy"] = False

    dry = {"hist": []}

    def dry_check(eng, items: int, strong: int) -> None:
        """Stop collecting once new posts stop yielding strong nuggets (judging carries on to the end)."""
        thr = float(st.get("STOP_WHEN_DRY") or 0)
        dry["hist"].append((items, strong))
        h = dry["hist"]
        if eng is None or thr <= 0 or getattr(eng, "stop_collect", False) or len(h) < 5:
            return
        # look back at least 4 saves, and further when collecting is slow, until 20,000 new posts are covered
        # (v10.1 looked back exactly 4 saves, so at ~4,000 posts a save the rule could never fire)
        j = len(h) - 5
        while j > 0 and h[-1][0] - h[j][0] < 20000:
            j -= 1
        d_items, d_strong = h[-1][0] - h[j][0], h[-1][1] - h[j][1]
        if d_items >= 20000 and d_strong * 10000 / d_items < thr:
            eng.stop_collect = True
            status.update(f"  collection has run dry ({d_strong * 10000 / d_items:.0f} strong nuggets per 10,000 new "
                          f"posts over the last {len(h) - 1 - j} saves, below {thr:g}): finishing the grading")

    prev = f" (it had reached {resume['last_save']})" if resume and resume.get("last_save") else ""
    if resume:
        ck["n"] = int(resume.get("last_save_n") or 0)       # carry on the save numbering
    status.update(("Resumed" if resume else "Started") + f" {run_name} with {VERSION}{prev}: {hours:g} h, quality first. "
                  f"Saves every {every / 60:.0f} min{' (resumable)' if st['SAVE_RESUME_DB'] else ''}. {folder_url}")
    harvester = Harvester(cfg, store, api, max_threads=100000, keyword_search=bool(st["KEYWORD_SEARCH"]), log=log,
                          extra_subs=_subs(st["EXTRA_ASK_SUBS"]), tick=checkpoint)
    family_subs = _subs(st.get("FAMILY_SUBS", ""))
    harvester.subs = harvester.subs + [s_ for s_ in family_subs if s_ not in harvester.subs]  # their ask-threads too
    hunt = None
    if float(st.get("HIDDEN_GEM_SHARE", 0) or 0) > 0:
        from .hunt import Hunt
        mh = list(cfg.seed_subs().get("labelled", [])) + family_subs   # test subs (gangstalking etc.) stay huntable
        hunt = Hunt(cfg, store, api, extra_subs=_subs(st.get("HUNT_SUBS", "")), skip_subs=mh, log=log)
    error = None
    eng = None
    try:
        eng = Engine(cfg, store, api, harvester, judge, log=log, checkpoint=checkpoint,
                     max_items_per_user=int(st["MAX_ITEMS_PER_USER"]), workers=int(st["JUDGE_WORKERS"]),
                     keyword_search=bool(st["KEYWORD_SEARCH"]), family_subs=family_subs,
                     backlog=backlog, backlog_limit=int(st["BULK_GRADE_LIMIT"]), regrade_old=bool(st["REGRADE_OLD"]),
                     grade_share=float(st.get("GRADE_TOP_SHARE", 1.0) or 1.0) if judge is not None else 1.0,
                     hunt=hunt, hunt_share=float(st.get("HIDDEN_GEM_SHARE", 0) or 0))
        engine["e"] = eng
        status.update("Collecting and judging (self-tuning: effort shifts to whichever route is finding the most)")
        eng.run(collect_until, judge_until)
    except Exception as e:  # noqa: BLE001
        error = _scrub(f"{e.__class__.__name__}: {e}")
        log("ERROR: " + error + "\n" + _scrub(traceback.format_exc()))
        status.update(f"ERROR ({error}). Exporting what was collected.")

    if grader is not None:
        store.set_state("claude:spent_usd", f"{grader.spent:.5f}")
        if backlog is not None and backlog.pending:
            status.update(f"  {sum(b['n'] for b in backlog.pending):,} posts still in Claude batches: the next session "
                          "collects them (batches keep their results for 29 days)")
    status.update("Final export: scoring, Google Sheet and files")
    pipeline.label(cfg, store)
    export(cfg, store, predict=export_predict())
    write_summary()
    write_browser()
    save_db()
    elapsed = (time.monotonic() - t0) / 3600
    n_items = store.count_items()
    n_users = len(pipeline.qualifying_authors(cfg, store))
    n_dia, n_nug, n_judged = counts()
    n_near = _count(cfg.export_dir / "diamonds.csv", "tier", "near-diamond", prefix=True)
    n_dust = _count(cfg.export_dir / "gold_dust.csv", "label", "gold dust")
    by_source = store.con.execute("SELECT source, count(*) FROM items GROUP BY 1 ORDER BY 2 DESC").fetchall()
    pred_line = (" Rows marked 'predicted ... (not graded)' were never graded: their predicted_grade comes from a "
                 "free learner (no language model) trained on the real grades, on the same scale. In testing it agreed "
                 "with Claude at about 0.77 (rank correlation); about 4 in 10 of its predicted diamonds were real "
                 "diamonds and 3 in 4 at least near-diamonds. Treat them as a reading list, not as grades."
                 if engine.get("e") is not None and engine["e"].model.trained else "")
    if free_mode:
        judge_line = (f"Free grading this session (no language model). {n_judged:,} posts carry real grades from "
                      "earlier sessions." + pred_line)
    else:
        judge_line = ""
    judge_line = judge_line or (f"Judged by {'Claude' if grader is not None else 'Gemini'} ({judge.describe()}) against a rubric: "
                  f"onset, insight, phenomenology, "
                  f"articulacy, plus stance (retrospective or current). 9-10 = diamond, 8 = near-diamond. "
                  f"{n_judged:,} posts judged in total." if judge is not None and n_judged else
                  f"{n_judged:,} posts judged in earlier sessions." if n_judged else
                  "No language-model judge was available, so diamonds are the strictest heuristic shortlist "
                  "(onset + insight + hindsight cues, 300+ words).") + ("" if free_mode else pred_line)
    readme = [
        f"Psychosis / bipolar first-person corpus — quality-first long run ({VERSION})",
        f"Run {run_name}{' (resumed)' if resume else ''} · {elapsed:.1f} h this session · {api.requests:,} archive requests",
        f"Collected {n_items:,} posts/comments · {n_dia:,} diamonds · {n_near:,} near-diamonds · {n_nug:,} strong nuggets · "
        f"{n_dust:,} gold dust · {n_users:,} self-disclosed users",
        "Where items came from: " + ", ".join(f"{s}: {n:,}" for s, n in by_source),
        "" if not error else f"NOTE: collection stopped early ({error}); results are partial.",
        "",
        "DIAMONDS",
        "The very best accounts: the subtle onset of symptoms, or deeply insightful retrospective reflection on an "
        "episode. " + judge_line + " The stance column separates looking-back accounts from onsets described as "
        "they happened. 'awaiting check' = screened by the fast model, not yet re-graded by the strongest one.",
        "",
        "HOW IT WORKS (v8)",
        "A self-tuning crawl: it keeps measuring how much likely-diamond material each route finds per request "
        "(ask-threads, writer histories, reply threads, random post and comment windows, title search) and spends "
        "its time on whichever is producing most. A learner trained on Gemini's scores predicts which unjudged posts "
        "are diamonds; those are judged first, and their writers and threads are followed first. run_summary.md has "
        "the per-route numbers. found_via shows each item's route.",
        "",
        "TABS",
        "diamonds · nuggets (retrospective accounts with hindsight) · short_nuggets (40-300 words, ranked by density) · "
        "gold_dust (written from inside an episode) · family (relatives and partners describing someone else's illness: "
        "collateral history, not used for training or diamonds) · plus users, disclosures, review_sample and timeline.",
        "",
        "PRIVACY",
        "Usernames and post ids are replaced with keyed hashes. Verbatim text is still searchable back to its "
        "author — paraphrase before showing anyone, and get ethics committee approval before publishing. "
        "The resume database in the _private folder holds real usernames: don't share that folder.",
    ]
    if eng is not None:
        readme += ["", "THIS SESSION"] + [ln for ln in eng.summary_lines()
                                          if ln.strip() and not ln.startswith(("# ", "|---"))]
    status.update("  writing Sheet tabs and uploading files")
    sh = ck["sheet"]
    if sh is None and store.get_state("sheet_id"):
        try:
            sh = open_or_create_sheet(gc, sheet_title, folder_id, store.get_state("sheet_id"))
        except Exception:  # noqa: BLE001
            sh = None
    store.close()
    links = push(cfg.export_dir, folder_id, folder_url, sheet_title, drive, gc, readme,
                 extra_files=[log_path, cfg_path], log=log, file_ids=ck["ids"], sh=sh)
    status.update(f"DONE ({elapsed:.1f} h). {n_dia:,} diamonds, {n_nug:,} strong nuggets. Sheet: {links['sheet']}")
    pipeline.set_log_file(None)
    links.update(run_name=run_name, error=error, nuggets=n_nug, diamonds=n_dia, items=n_items, resumed=bool(resume),
                 judged=n_judged)
    return links


def make_claude_grader(st: dict, store, drive, folder_id: str, wd: Path, cfg, log, status):
    """The v10 grader: API key from Colab secrets, tuning files from the run folder, spend carried across sessions."""
    import json
    from . import claude_grader as cg
    key = cg.api_key()
    if not key:
        status.update("  No ANTHROPIC_API_KEY in Colab's secrets, so nothing is being graded this session "
                      "(collecting carries on; diamonds fall back to the heuristic shortlist). Add the key and resume.")
        return None
    try:
        client = cg.make_client(key)
    except Exception as e:  # noqa: BLE001
        status.update(f"  couldn't start the Claude grader ({_scrub(str(e))[:120]}); is the anthropic package installed?")
        return None

    def fetch(name: str):
        try:
            f = [x for x in list_children(drive, folder_id, name) if x["name"] == name]
            if not f:
                return None
            p = wd / name
            download_file(drive, f[0]["id"], p)
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            log(f"  couldn't read {name} ({_scrub(str(e))[:80]})")
            return None
    gs, grades, conf = fetch("grading_set.json"), fetch("gold_grades.json"), fetch("grader_config.json")
    gold = cg.load_gold(gs, grades) if gs and grades else []
    model = str(st.get("CLAUDE_MODEL") or cg.MODEL)
    budget = float(st.get("MAX_SPEND_USD") or 0)
    spent = float(store.get_state("claude:spent_usd", "0") or 0)
    mode = str(st.get("TUNE_GRADER", "auto")).lower()
    rubric_of = lambda c: cg.VARIANTS.get((c or {}).get("variant", ""), {}).get("rubric")
    stale = (conf is None or conf.get("model") != model or int(conf.get("gold_n", 0)) < len(gold)
             or rubric_of(conf) != cg.CURRENT_RUBRIC)          # a new brief: re-tune, then everything is re-graded
    if (mode.startswith("always") or (mode.startswith("auto") and stale)) and budget - spent > 0.5:
        secret = (store.get_state("secret_key") or "")
        silver = cg.silver_sample(store, n=120, exclude_keys={g["k"] for g in gold}, secret=secret)
        if gold or silver:
            status.update(f"  tuning the Claude grader ({cg.CURRENT_RUBRIC} brief: severe episodes first) on "
                          f"{len(gold)} of your grades and {len(silver)} older grades (10-30 min)")
            try:
                conf = cg.tune(client, gold, silver, model=model, log=log, budget_usd=min(2.0, budget - spent),
                               variants=[v for v, x in cg.VARIANTS.items() if x["rubric"] == cg.CURRENT_RUBRIC])
                spent += conf.get("tuning_usd", 0.0)
                store.set_state("claude:spent_usd", f"{spent:.5f}")
                cfg.export_dir.mkdir(parents=True, exist_ok=True)
                (cfg.export_dir / "grader_config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=1),
                                                                    encoding="utf-8")
                (cfg.export_dir / "grader_tuning.md").write_text(cg.report_md(conf), encoding="utf-8")
                best = next((r for r in conf["report"] if r["variant"] == conf["variant"]), {})
                status.update(f"  grader tuned: {conf['variant']} (agreement with you "
                              f"{cg._f(best.get('rho_gold'))}, with the old grades {cg._f(best.get('rho_silver'))}); "
                              f"US${conf.get('tuning_usd', 0):.2f}")
            except Exception as e:  # noqa: BLE001
                msg = _scrub(str(e))
                if "couldn't be read" in msg or any(w in msg.lower() for w in ("credit balance", "authentication",
                                                                                "invalid x-api-key")):
                    status.update(f"  Claude grader stopped for this session: {msg[:300]}")
                    return None
                status.update(f"  grader tuning failed ({msg[:160]}); using the default prompt")
    grader = cg.grader_from_config(client, conf, budget_usd=budget, spent_usd=spent, log=log, model=model)
    probe = (gold[0]["text"] if gold else None) or (cg.silver_sample(store, n=6)[:1] or [{}])[0].get("text")
    if probe:           # one real grading before anything runs in bulk: a readable reply or no grading at all
        try:
            ok = grader.rate(probe) is not None
        except Exception as e:  # noqa: BLE001
            ok, grader.last_bad = False, _scrub(str(e))[:240]
        if not ok:
            status.update(f"  Claude grader test failed, so no grading this session ({grader.last_bad[:240]})")
            return None
    a, b = grader.calibration
    try:            # a re-tune can move the calibration: re-apply it to this prompt's earlier grades (no API calls)
        store.con.execute("UPDATE judgments SET score = round(least(10.0, greatest(1.0, ? + ? * raw_score)), 2) "
                          "WHERE model = ? AND raw_score IS NOT NULL", [a, b, grader.label])
    except Exception as e:  # noqa: BLE001
        log(f"  couldn't re-apply the calibration ({_scrub(str(e))[:80]})")
    status.update(f"  grading with {grader.label}: US${spent:.2f} of US${budget:.2f} spent so far"
                  + (f", tuned on {conf.get('gold_n', 0)} of your grades" if conf else ", default prompt (not tuned)"))
    return grader


def _media(path: Path):
    from googleapiclient.http import MediaFileUpload
    return MediaFileUpload(str(path), mimetype="application/octet-stream", resumable=True)


def _count(path: Path, col: str, value: str, prefix: bool = False) -> int:
    import csv
    if not Path(path).exists():
        return 0
    n = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = row.get(col) or ""
            if (prefix and v.startswith(value)) or (not prefix and v == value):
                n += 1
    return n
