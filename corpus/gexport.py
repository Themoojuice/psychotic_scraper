"""Push exports to Google Drive (files) and Google Sheets (browsable tabs).

Clients are passed in: in Colab, `drive = googleapiclient.discovery.build('drive', 'v3')` and
`gc = gspread.authorize(google.auth.default()[0])`. Tests pass fakes.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

FOLDER_MIME = "application/vnd.google-apps.folder"
CELL_CAP = 45000          # Sheets hard limit is 50,000 characters per cell
MIME = {".csv": "text/csv", ".md": "text/markdown", ".txt": "text/plain",
        ".parquet": "application/octet-stream", ".duckdb": "application/octet-stream",
        ".yaml": "text/plain"}


def make_folder(drive, name: str, parent_id: str) -> tuple[str, str]:
    f = drive.files().create(body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
                             fields="id,webViewLink", supportsAllDrives=True).execute()
    return f["id"], f.get("webViewLink", f"https://drive.google.com/drive/folders/{f['id']}")


def upload(drive, path: Path, parent_id: str, file_id: str | None = None) -> str:
    from googleapiclient.http import MediaFileUpload
    media = MediaFileUpload(str(path), mimetype=MIME.get(Path(path).suffix, "application/octet-stream"),
                            resumable=Path(path).stat().st_size > 5_000_000)
    if file_id:
        f = drive.files().update(fileId=file_id, media_body=media, fields="id,webViewLink",
                                 supportsAllDrives=True).execute()
    else:
        f = drive.files().create(body={"name": Path(path).name, "parents": [parent_id]}, media_body=media,
                                 fields="id,webViewLink", supportsAllDrives=True).execute()
    return f.get("webViewLink", f["id"])


def sync_folder(drive, local_dir: Path, folder_id: str, ids: dict, extra: list[Path] = (), log=print) -> None:
    """Upload every file in local_dir (plus extras), overwriting earlier uploads of the same name."""
    files = sorted(p for p in Path(local_dir).iterdir() if p.is_file()) + [Path(p) for p in extra if Path(p).exists()]
    for p in files:
        try:
            if p.name in ids:
                upload(drive, p, folder_id, file_id=ids[p.name])
            else:
                f = drive.files().create(body={"name": p.name, "parents": [folder_id]}, media_body=_media_for(p),
                                         fields="id", supportsAllDrives=True).execute()
                ids[p.name] = f["id"]
        except Exception as e:  # noqa: BLE001
            log(f"  checkpoint upload failed for {p.name}: {e}")


def _media_for(path: Path):
    from googleapiclient.http import MediaFileUpload
    return MediaFileUpload(str(path), mimetype=MIME.get(Path(path).suffix, "application/octet-stream"),
                           resumable=Path(path).stat().st_size > 5_000_000)


def list_children(drive, parent_id: str, name_contains: str | None = None, folders_only: bool = False) -> list[dict]:
    q = [f"'{parent_id}' in parents", "trashed = false"]
    if name_contains:
        q.append(f"name contains '{name_contains}'")
    if folders_only:
        q.append(f"mimeType = '{FOLDER_MIME}'")
    res = drive.files().list(q=" and ".join(q), orderBy="createdTime desc", pageSize=100,
                             fields="files(id,name,webViewLink,createdTime)", supportsAllDrives=True,
                             includeItemsFromAllDrives=True).execute()
    return res.get("files", [])


def download_file(drive, file_id: str, dest: Path) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(drive, "download_to"):          # test double
        return drive.download_to(file_id, dest)
    from googleapiclient.http import MediaIoBaseDownload
    req = drive.files().get_media(fileId=file_id, supportsAllDrives=True)
    with open(dest, "wb") as fh:
        dl = MediaIoBaseDownload(fh, req, chunksize=64 * 1024 * 1024)
        done = False
        while not done:
            _, done = dl.next_chunk()


def find_project_folder(drive, name: str = "Psych_scrape", create: bool = True) -> dict | None:
    """The Drive folder runs go into, found by name, so the notebook needs no folder ID. If several folders share the
    name, one that already holds longrun_ folders wins, then the most recently changed. Made in My Drive if missing."""
    safe = name.replace("\\", "\\\\").replace("'", "\\'")
    res = drive.files().list(q=f"name = '{safe}' and mimeType = '{FOLDER_MIME}' and trashed = false",
                             orderBy="modifiedTime desc", pageSize=20, fields="files(id,name,webViewLink)",
                             supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
    found = res.get("files", [])
    if len(found) > 1:
        found = [f for f in found if list_children(drive, f["id"], "longrun_", folders_only=True)] or found
    if found:
        f = found[0]
        return {"id": f["id"], "name": f.get("name", name), "created": False, "matches": len(res.get("files", []))}
    if not create:
        return None
    f = drive.files().create(body={"name": name, "mimeType": FOLDER_MIME}, fields="id,name,webViewLink",
                             supportsAllDrives=True).execute()
    return {"id": f["id"], "name": f.get("name", name), "created": True, "matches": 0}


PRIVATE_NAME = "_private (raw usernames - do not share)"


def find_resumable(drive, parent_id: str, with_status: bool = False) -> dict | None:
    """Most recent longrun_ folder that holds a saved database. With `with_status`, also reads its status.txt:
    `finished` (it reached DONE) and `last_save` (its last progress line)."""
    for f in list_children(drive, parent_id, "longrun_", folders_only=True):
        priv = list_children(drive, f["id"], "_private", folders_only=True)
        if not priv:
            continue
        dbs = list_children(drive, priv[0]["id"], "corpus.duckdb")
        if dbs:
            out = {"folder_id": f["id"], "folder_name": f["name"],
                   "folder_url": f.get("webViewLink", f"https://drive.google.com/drive/folders/{f['id']}"),
                   "private_id": priv[0]["id"], "db_id": dbs[0]["id"], "finished": False, "last_save": ""}
            if with_status:
                out.update(read_status(drive, f["id"]))
            return out
    return None


def read_status(drive, folder_id: str) -> dict:
    import tempfile
    try:
        sf = list_children(drive, folder_id, "status.txt")
        if not sf:
            return {}
        tmp = Path(tempfile.mkdtemp()) / "status.txt"
        download_file(drive, sf[0]["id"], tmp)
        lines = tmp.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:  # noqa: BLE001
        return {}
    import re
    saves = [m for m in (re.search(r"\bsave (\d+): (.*)", ln) for ln in lines) if m]
    last = saves[-1] if saves else None
    summary = re.sub(r"\s*\(files in the run folder are up to date\)", "", last.group(2)).strip() if last else ""
    return {"finished": any("DONE (" in ln for ln in lines), "last_save": summary,
            "last_save_n": int(last.group(1)) if last else 0}


class StatusFile:
    """A small status.txt in the run folder, overwritten as the run progresses (readable from the Drive app)."""

    def __init__(self, drive, folder_id: str, local: Path, file_id: str | None = None, lines: list[str] | None = None):
        self.drive, self.folder_id, self.local = drive, folder_id, Path(local)
        self.file_id: str | None = file_id
        self.lines: list[str] = list(lines or [])

    def update(self, msg: str) -> None:
        self.lines.append(time.strftime("%H:%M:%S ") + msg)
        self.local.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        try:
            if self.file_id is None:
                f = self.drive.files().create(
                    body={"name": "status.txt", "parents": [self.folder_id]},
                    media_body=_media(self.local), fields="id", supportsAllDrives=True).execute()
                self.file_id = f["id"]
            else:
                self.drive.files().update(fileId=self.file_id, media_body=_media(self.local),
                                          supportsAllDrives=True).execute()
        except Exception as e:  # noqa: BLE001 — status is best-effort
            print(f"  (status upload failed: {e})")


def _media(path: Path):
    from googleapiclient.http import MediaFileUpload
    return MediaFileUpload(str(path), mimetype="text/plain", resumable=False)


# ------------------------------------------------------------------ sheets
def _clean(v):
    if v is None:
        return ""
    if isinstance(v, float) and v != v:   # NaN
        return ""
    if isinstance(v, (int, float, bool)):
        return v
    s = str(v)
    return s if len(s) <= CELL_CAP else s[:CELL_CAP] + " …[truncated]"


def _retry(fn, *a, **kw):
    delay = 20
    for attempt in range(6):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if attempt < 5 and any(t in msg for t in ("429", "RATE_LIMIT", "Quota", "quota", "500", "503")):
                time.sleep(delay); delay = min(delay * 2, 120); continue
            raise


def write_tab(sh, title: str, rows: list[list], first: bool = False, chunk: int = 2000) -> None:
    rows = [[_clean(c) for c in r] for r in rows] or [["(no rows)"]]
    ncols = max(len(r) for r in rows)
    if first:
        ws = sh.sheet1
        _retry(ws.clear)
        _retry(ws.update_title, title)
        _retry(ws.resize, rows=len(rows), cols=ncols)
    else:
        ws = _existing_tab(sh, title)
        if ws is None:
            ws = _retry(sh.add_worksheet, title=title, rows=len(rows), cols=ncols)
        else:                       # a sheet refreshed during the run: overwrite the tab
            _retry(ws.clear)
            _retry(ws.resize, rows=len(rows), cols=ncols)
    for i in range(0, len(rows), chunk):
        _retry(ws.update, values=rows[i:i + chunk], range_name=f"A{i + 1}", value_input_option="RAW")
        time.sleep(1.1)      # stay under Sheets' per-minute write quota
    try:
        if len(rows) > 1 and title != "README":
            ws.freeze(rows=1)
    except Exception:  # noqa: BLE001
        pass


def _existing_tab(sh, title: str):
    try:
        for ws in sh.worksheets():
            if ws.title == title:
                return ws
    except Exception:  # noqa: BLE001
        return None
    return None


def open_or_create_sheet(gc, title: str, folder_id: str, sheet_id: str | None = None):
    if sheet_id:
        try:
            return _retry(gc.open_by_key, sheet_id)
        except Exception:  # noqa: BLE001
            pass
    return _retry(gc.create, title, folder_id=folder_id)


def sheet_url(sh) -> str:
    return getattr(sh, "url", None) or f"https://docs.google.com/spreadsheets/d/{sh.id}"


def progress_sheet(sh, readme_lines: list[str], export_dir: Path, log=print) -> None:
    """Refresh just the README and diamonds tabs during a run (the full set is written at the end)."""
    write_tab(sh, "README", [[ln] for ln in readme_lines], first=True)
    rows = read_csv(Path(export_dir) / "diamonds.csv", cap=200, text_cols=("text",), text_cap=8000)
    if rows:
        write_tab(sh, "diamonds", rows)
    log(f"  progress sheet refreshed ({max(0, len(rows) - 1)} judged rows)")


def read_csv(path: Path, cap: int | None = None, text_cols: tuple[str, ...] = (), text_cap: int = CELL_CAP) -> list[list]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        r = list(csv.reader(f))
    if not r:
        return []
    header, body = r[0], r[1:]
    idx = [header.index(c) for c in text_cols if c in header]
    if cap is not None:
        body = body[:cap]
    for row in body:
        for i in idx:
            if i < len(row) and len(row[i]) > text_cap:
                row[i] = row[i][:text_cap] + " …"
    return [header] + body


def read_parquet(path: Path, cap: int, text_col: str = "text", text_cap: int = 1500) -> tuple[list[list], int]:
    if not Path(path).exists():
        return [], 0
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    n = t.num_rows
    t = t.slice(0, cap)
    cols = t.column_names
    data = t.to_pydict()
    rows = [cols]
    for i in range(t.num_rows):
        row = []
        for c in cols:
            v = data[c][i]
            if c == text_col and isinstance(v, str) and len(v) > text_cap:
                v = v[:text_cap] + " …"
            row.append(v if isinstance(v, (int, float, bool, str)) or v is None else str(v))
        rows.append(row)
    return rows, n


def push(export_dir: Path, run_folder_id: str, run_folder_url: str, title: str, drive, gc,
         readme_lines: list[str], extra_files: list[Path] = (), sheet_rows_cap: int = 10000, log=print,
         file_ids: dict | None = None, sh=None) -> dict:
    export_dir = Path(export_dir)
    links = {}
    files = sorted(p for p in export_dir.iterdir() if p.is_file()) + [Path(p) for p in extra_files if Path(p).exists()]
    if file_ids is not None:        # checkpointed run: overwrite earlier uploads instead of duplicating them
        sync_folder(drive, export_dir, run_folder_id, file_ids, extra=list(extra_files), log=log)
        links = {p.name: file_ids.get(p.name, "") for p in files}
        files = []
    for p in files:
        try:
            links[p.name] = upload(drive, p, run_folder_id)
            log(f"  uploaded {p.name}")
        except Exception as e:  # noqa: BLE001
            log(f"  upload failed for {p.name}: {e}")

    if sh is None:
        sh = _retry(gc.create, title, folder_id=run_folder_id)
    readme = [[ln] for ln in readme_lines] + [[""], ["Files in the run folder:"], [run_folder_url]]
    readme += [[f"{name}"] for name in links]
    write_tab(sh, "README", readme, first=True)
    tabs = [
        ("diamonds", read_csv(export_dir / "diamonds.csv", cap=200, text_cols=("text",), text_cap=8000)),
        ("nuggets", read_csv(export_dir / "nuggets.csv", cap=300, text_cols=("text",), text_cap=3000)),
        ("short_nuggets", read_csv(export_dir / "short_nuggets.csv", cap=300, text_cols=("text",), text_cap=2500)),
        ("gold_dust", read_csv(export_dir / "gold_dust.csv", cap=200, text_cols=("text",), text_cap=2000)),
        ("family", read_csv(export_dir / "family.csv", cap=200, text_cols=("text",), text_cap=3000)),
        ("topics", read_csv(export_dir / "topic_summary.csv")),
        ("sampling_summary", read_csv(export_dir / "sampling_summary.csv")),
        ("volume_by_year", read_csv(export_dir / "volume_by_year.csv")),
        ("users", read_csv(export_dir / "users.csv")),
        ("review_sample", read_csv(export_dir / "review_sample.csv")),
        ("disclosures", read_csv(export_dir / "disclosures.csv", cap=sheet_rows_cap, text_cols=("sentence",))),
        ("quote_bank", read_csv(export_dir / "quote_bank.csv")),
    ]
    tl, n_tl = read_parquet(export_dir / "timeline.parquet", sheet_rows_cap)
    if tl:
        tabs.append(("timeline" + (f" (first {sheet_rows_cap:,} of {n_tl:,})" if n_tl > sheet_rows_cap else ""), tl))
    for name, rows in tabs:
        if rows:
            write_tab(sh, name, rows)
            log(f"  sheet tab {name}: {len(rows) - 1:,} rows")
    return {"sheet": sheet_url(sh), "folder": run_folder_url, "files": links}
