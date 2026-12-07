"""Data bundle for the corpus reader (the HTML browser).

Writes compact JSON shards next to the other exports:
  browser_manifest.json   run name, when it was generated, counts, and the list of shard files
  browser_01.json ...     {"records": [...]} — each under ~1.2 MB, best material first

The reader page finds the newest browser_manifest.json in the user's Google Drive (through their own Drive
connector), downloads the shards it lists and renders them; nothing is stored in the page itself. A long run
rewrites these files at every save, so reopening the reader shows the latest data.

Built from the CSV exports (diamonds.csv, nuggets.csv, short_nuggets.csv, gold_dust.csv), so the same code
serves a run in Colab and a one-off snapshot made from files already in Drive. Usernames are already
pseudonymised and text scrubbed by export.py.

Record keys (short, to keep shards small):
  k item key · c category (nugget | short | gold | family) · tp topics from the judge · kt keyword topics · s judge score (null if not judged) · p predicted score (on the judge's scale from v12) · psv predicted severity (0-3)
  st stance · o/i/ph/a onset, insight, phenomenology, articulacy (0-3) · n judge note · jb judged by
  pv/pj an earlier model's score and name (v10 re-grades) · sv severity of the episode, 0-3 (v11)
  h heuristic score · sub community · d date · kd post|comment · w words · v found via · u pseudonym
  g self-disclosed group · x text
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

csv.field_size_limit(10 ** 9)
TEXT_CAP = 12000
SHARD_BYTES = 1_200_000
MAX_NUGGETS = 2500
MAX_SHORT = 2000
MAX_GOLD = 2000
MAX_FAMILY = 2000


def _f(v):
    try:
        return round(float(v), 2) if v not in ("", None) else None
    except ValueError:
        return None


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _base(r: dict, cat: str) -> dict:
    text = r.get("text") or ""
    if len(text) > TEXT_CAP:
        text = text[:TEXT_CAP].rsplit(" ", 1)[0] + " […]"
    return {"k": r.get("item_key", ""), "c": cat, "s": None, "p": None, "sub": r.get("subreddit", ""),
            "d": r.get("date", ""), "kd": r.get("kind", ""), "w": _i(r.get("words")), "v": r.get("found_via", ""),
            "u": r.get("pseudo_id", ""), "g": r.get("self_disclosed_group", ""), "x": text,
            **({"kt": kt} if (kt := [t for t in (r.get("keyword_topics") or "").split(",") if t]) else {})}


def build_records(export_dir: Path, predict=None) -> list[dict]:
    """Merge the CSV exports into one list of records (each item once; judged information wins).

    `predict(list_of_texts) -> list_of_scores` adds the learner's predicted judge score (1-10)."""
    ex = Path(export_dir)
    by_key: dict[str, dict] = {}
    for name, cat, cap in (("nuggets.csv", "nugget", MAX_NUGGETS), ("short_nuggets.csv", "short", MAX_SHORT),
                           ("gold_dust.csv", "gold", MAX_GOLD), ("family.csv", "family", MAX_FAMILY)):
        n = 0
        for r in _rows(ex / name):
            if name == "nuggets.csv" and r.get("label") != "nugget":
                continue            # strong nuggets only; partials stay in the CSV
            if n >= cap:
                break
            k = r.get("item_key")
            if not k or k in by_key:
                continue
            rec = _base(r, cat)
            rec["h"] = _f(r.get("nugget_score"))
            by_key[k] = rec
            n += 1
    for r in _rows(ex / "diamonds.csv"):
        k = r.get("item_key")
        if not k:
            continue
        rec = by_key.get(k) or _base(r, "nugget")
        if r.get("judge_score") not in ("", None):
            rec.update(s=_f(r["judge_score"]), st=r.get("stance", ""), o=_i(r.get("onset")), i=_i(r.get("insight")),
                       ph=_i(r.get("phenomenology")), a=_i(r.get("articulacy")), n=r.get("judge_note", ""),
                       jb=r.get("judged_by", ""))
            if r.get("severity") not in ("", None):           # v11: how severe the episode was, 0-3
                rec.update(sv=_f(r["severity"]))
            if r.get("earlier_score") not in ("", None):      # v10: the grade an earlier model gave (Gemini)
                rec.update(pv=_f(r["earlier_score"]), pj=r.get("earlier_judge", ""))
            tp = [t for t in (r.get("topics") or "").split(",") if t]
            if tp:
                rec["tp"] = tp
            if "awaiting" in (r.get("tier") or ""):
                rec["aw"] = 1
        elif r.get("predicted_grade") not in ("", None):      # v12: the learner's grade for an ungraded post
            rec["p"] = _f(r["predicted_grade"])
            if r.get("predicted_severity") not in ("", None):
                rec["psv"] = _f(r["predicted_severity"])
        rec.setdefault("h", _f(r.get("diamond_prescore")))
        by_key[k] = rec
    recs = list(by_key.values())
    own = [r for r in recs if r["c"] != "family"]      # the learner knows first-person accounts only
    if predict is not None and own:
        try:
            for rec, p in zip(own, predict([r["x"] for r in own])):
                rec["p"] = round(float(p), 1)
        except Exception:  # noqa: BLE001 — predictions are a nice-to-have
            pass
    recs.sort(key=lambda r: (r["c"] == "family", -(r["s"] if r["s"] is not None else -1), -(r["p"] or 0),
                             -(r.get("h") or 0)))
    return recs


def write_shards(records: list[dict], out_dir: Path, run_name: str, note: str = "",
                 shard_bytes: int = SHARD_BYTES) -> list[Path]:
    """Write browser_manifest.json and browser_NN.json files; returns their paths (manifest last)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards: list[list[str]] = [[]]
    size = 0
    for r in records:
        line = json.dumps(r, ensure_ascii=False, separators=(",", ":"))
        if size + len(line) > shard_bytes and shards[-1]:
            shards.append([])
            size = 0
        shards[-1].append(line)
        size += len(line) + 2
    paths, names = [], []
    for i, lines in enumerate(shards, 1):
        name = f"browser_{i:02d}.json"
        p = out / name
        p.write_text('{"records":[\n' + ",\n".join(lines) + "\n]}\n", encoding="utf-8")
        paths.append(p)
        names.append({"name": name, "n": len(lines)})
    for old in out.glob("browser_[0-9][0-9].json"):      # fewer shards than last time: drop the leftovers
        if old.name not in {s["name"] for s in names}:
            old.unlink()
    judged = [r for r in records if r["s"] is not None]
    counts = {"diamond": sum(1 for r in judged if r["s"] >= 9), "near": sum(1 for r in judged if 8 <= r["s"] < 9),
              "judged": len(judged), "nugget": sum(1 for r in records if r["c"] == "nugget"),
              "short": sum(1 for r in records if r["c"] == "short"), "gold": sum(1 for r in records if r["c"] == "gold"),
              "family": sum(1 for r in records if r["c"] == "family"),
              "total": len(records), "predicted": sum(1 for r in records if r.get("p") is not None)}
    man = {"format": 1, "run": run_name, "note": note,
           "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "counts": counts, "shards": names}
    mp = out / "browser_manifest.json"
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return paths + [mp]


def export_browser(export_dir: Path, run_name: str, predict=None, note: str = "") -> list[Path]:
    return write_shards(build_records(export_dir, predict=predict), export_dir, run_name, note=note)
