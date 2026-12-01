"""Build the self-contained Colab notebook (the corpus package is embedded as a base64 zip)."""
import base64
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# usage: python build_notebook.py [drive-folder-id] [output.ipynb]
# The copy kept in the public repo is built with no folder ID: the notebook then finds the Drive folder by name.
FOLDER_ID = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "notebooks" / "psychosis_corpus_colab.ipynb"
VERSION = re.search(r'VERSION = "([^"]+)"', (ROOT / "corpus" / "long_run.py").read_text()).group(1)

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT / "corpus").iterdir()):
        if p.suffix in (".py", ".yaml"):
            z.write(p, f"corpus/{p.name}")
PKG_B64 = base64.b64encode(buf.getvalue()).decode()


def md(text, cid):
    return {"cell_type": "markdown", "metadata": {"id": cid}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text, cid, form=True):
    meta = {"id": cid}
    if form:
        meta["cellView"] = "form"
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = f"""
# Psychosis / bipolar first-person corpus: {VERSION}, self-tuning, with a live reader

Runs on its own for as many hours as you set, hunting for the best first-person accounts of psychosis and mania.
- **Diamonds:** the very best accounts, describing the subtle onset of symptoms or reflecting with deep insight on an
  episode. Gemini (built into Colab, no key needed) grades them against a rubric: onset, insight, phenomenology,
  articulacy. A score of 9–10 makes a diamond. A new **stance** column says whether it looks back on an episode or
  describes an onset as it happened.
- **Nuggets:** retrospective accounts written with hindsight. **Short nuggets** are brief but dense ones.
  **Gold dust** is written from inside an episode.

**What's new in v9.6**
- **A sharper learner.** The model that predicts Gemini's score (and so decides what gets judged and whose writing to
  follow) was rebuilt and tested on the 628 posts judged so far: three in four diamonds now land in its top fifth,
  up from three in five. It blends a word model, Gemini's sub-scores and decision trees on the writing cues.

**From v9.5**
- **Every account is tagged with topics** (voices, persecution, catatonia, insight and so on): a keyword_topics column in
  every tab and CSV, alongside Gemini's tags for the posts it judges, plus a **topics** tab counting each one.

**From v9.4**
- **Opens straight from GitHub,** so the link on the project page always runs the latest version.
- **Keeps adding to the same corpus by default:** RESUME now starts on "resume latest", so a new session carries on
  the last run instead of starting an empty one.
- **Finds your Drive folder by name** (Psych_scrape unless you change DRIVE_FOLDER_NAME), so no folder ID is needed.

**From v9.3**
- **Easier on Colab's AI allowance:** Gemini Flash only by default (Pro re-grading is optional), so the allowance lasts.
- **Optional own key:** a Gemini API key saved as the Colab secret GEMINI_API_KEY is used instead of the allowance.

**From v9**
- **Family accounts.** Relatives and partners describing someone else's psychosis or mania get their own category
  (collateral history), including from r/SchizoFamilies, r/BipolarSOs and r/family_of_bipolar.
- **Topics.** Gemini tags each post it judges with the phenomena it describes (voices, persecution, catatonia and so
  on), and the reader filters on them.
- **Live reader.** Every save also writes small `browser_*.json` files to the run folder. The corpus reader page
  (in Claude) reads them from your Drive, so it shows the latest accounts whenever you open it.
- **Kinder to Colab's AI budget.** When Colab's Gemini allowance runs out, it drops the expensive Pro model first, then
  waits 15, 30 and 60 minutes between tries instead of retrying every few minutes. Waiting posts stay in the queue.

**From v8**
- **Judging never stops.** Gemini grades posts the whole time downloads are running, not just at each save. A fast
  model screens; anything scoring 7+ is re-graded by the strongest model.
- **It learns what a diamond looks like.** A small model trains on Gemini's scores and decides what to judge next and
  whose writing to follow.
- **It tunes itself.** It measures how much diamond-like material each route finds (ask-threads, writers' histories,
  reply threads, random samples, title search) and spends its time on whichever is working best.
- **It resumes by itself.** If the last run was cut off (like v7's), it carries on in the same folder.
- **Live Sheet:** a Google Sheet with the diamonds so far appears in the run folder within 15 minutes and refreshes
  hourly.

**To run:**
1. Leave the settings as they are (8 hours, carrying on the latest run) or change RUN_HOURS.
2. Tap ▶ on each grey box in turn, top to bottom. Step 2 asks for Google permission, then says whether it will
   continue the last run or start a new one.
3. Leave the tab open on a laptop that's plugged in and set not to sleep. If it does stop, open this link again and
   tap ▶ on each box: it picks up from the last save.

Opened from GitHub, Colab warns that the notebook wasn't written by Google: choose **Run anyway**.

The data comes from the [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) Reddit archive. Usernames are
replaced with keyed hashes in every export. Verbatim text can be traced back to its author, so paraphrase before
sharing. The resume database in the run's `_private` folder holds real usernames: don't share that folder.
"""

SETTINGS = f"""
#@title Settings
DRIVE_FOLDER_NAME = "Psych_scrape"  #@param {{type:"string"}}
DRIVE_FOLDER_ID = "{FOLDER_ID}"  #@param {{type:"string"}}
RUN_HOURS = 8  #@param {{type:"slider", min:0.5, max:12, step:0.5}}
RESUME = "resume latest"  #@param ["resume latest", "new run", "auto"]
USE_AI_JUDGE = True  #@param {{type:"boolean"}}
USE_PRO_CONFIRM = False  #@param {{type:"boolean"}}
JUDGE_WORKERS = 2  #@param {{type:"integer"}}
CHECKPOINT_MINUTES = 15  #@param {{type:"integer"}}
SHEET_EVERY_MINUTES = 60  #@param {{type:"integer"}}
SAVE_RESUME_DB = True  #@param {{type:"boolean"}}
MODE = "quality first"  #@param ["quality first", "balanced"]
EXTRA_ASK_SUBS = "AskReddit, NoStupidQuestions, TooAfraidToAsk"  #@param {{type:"string"}}
FAMILY_SUBS = "SchizoFamilies, BipolarSOs, family_of_bipolar"  #@param {{type:"string"}}
LABELLED_SUBS = "schizophrenia, Schizoaffective, psychosis, bipolar, BipolarReddit, bipolar2"  #@param {{type:"string"}}
TEST_SUBS = "Gangstalking, TargetedIndividuals"  #@param {{type:"string"}}
MAX_ITEMS_PER_USER = 500  #@param {{type:"integer"}}
KEYWORD_SEARCH = True  #@param {{type:"boolean"}}
START = "2008-01"  #@param {{type:"string"}}
END = "2026-11"  #@param {{type:"string"}}
#@markdown **DRIVE_FOLDER_NAME**: the Drive folder runs go into, found by name (made if it doesn't exist). DRIVE_FOLDER_ID, if filled in, wins.<br>
#@markdown **RESUME**: "resume latest" keeps adding to the most recent run, even one that finished (a new run starts only if there is none).
#@markdown "new run" always starts fresh; "auto" carries on only a run that was cut off before finishing.<br>
#@markdown **JUDGE_WORKERS**: how many Gemini gradings run at once alongside the downloads.<br>
#@markdown **USE_PRO_CONFIRM**: also re-grade 7+ posts with Gemini Pro. Off by default: Pro used up Colab's AI allowance within an hour.<br>
#@markdown **Your own Gemini key (optional):** save it as a Colab secret named GEMINI_API_KEY (key icon in the left bar) and allow notebook access; the judge then uses it instead of Colab's built-in allowance.<br>
#@markdown **SAVE_RESUME_DB**: saves the working database (real usernames) to a private subfolder so a run can resume.
"""

INSTALL = f"""
#@title 1 · Install (about 30 seconds)
import base64, io, subprocess, sys, zipfile, pathlib
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "duckdb>=1.1", "zstandard", "gspread>=5", "google-genai"], check=True)
PKG_B64 = "{PKG_B64}"
pkg_dir = pathlib.Path("/content/psychosis_corpus_pkg")
pkg_dir.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PKG_B64))).extractall(pkg_dir)
if str(pkg_dir) not in sys.path:
    sys.path.insert(0, str(pkg_dir))
for _m in [m for m in sys.modules if m == "corpus" or m.startswith("corpus.")]:
    del sys.modules[_m]          # if an older version was loaded in this session, use this one
import duckdb, corpus.long_run  # noqa: F401
# if the Settings box was skipped, fall back to its defaults
for _k, _v in dict(DRIVE_FOLDER_NAME="Psych_scrape", DRIVE_FOLDER_ID="{FOLDER_ID}", RUN_HOURS=8, RESUME="resume latest", USE_AI_JUDGE=True, USE_PRO_CONFIRM=False, JUDGE_WORKERS=2,
                   CHECKPOINT_MINUTES=15, SHEET_EVERY_MINUTES=60, SAVE_RESUME_DB=True, MODE="quality first",
                   EXTRA_ASK_SUBS="AskReddit, NoStupidQuestions, TooAfraidToAsk",
                   FAMILY_SUBS="SchizoFamilies, BipolarSOs, family_of_bipolar",
                   LABELLED_SUBS="schizophrenia, Schizoaffective, psychosis, bipolar, BipolarReddit, bipolar2",
                   TEST_SUBS="Gangstalking, TargetedIndividuals", MAX_ITEMS_PER_USER=500, KEYWORD_SEARCH=True,
                   START="2008-01", END="2026-11").items():
    globals().setdefault(_k, _v)
try:
    import sklearn  # noqa: F401
    _sk = "learner ready"
except Exception:  # noqa: BLE001
    _sk = "learner will use cue counts only"
print(f"✓ Ready ({VERSION} · DuckDB {{duckdb.__version__}} · {{_sk}})")
"""

CONNECT = """
#@title 2 · Connect Google Drive and Sheets (approve the prompts)
from google.colab import auth
auth.authenticate_user()
import gspread, requests
from google.auth import default
from googleapiclient.discovery import build
creds, _ = default()
gc = gspread.authorize(creds)
drive = build("drive", "v3", cache_discovery=False)
from corpus.gexport import find_project_folder
if not str(DRIVE_FOLDER_ID).strip():
    _pf = find_project_folder(drive, str(DRIVE_FOLDER_NAME).strip() or "Psych_scrape")
    DRIVE_FOLDER_ID = _pf["id"]
    if _pf["created"]:
        print(f"✓ No Drive folder called {_pf['name']} yet, so one was made in My Drive")
    elif _pf["matches"] > 1:
        print(f"– {_pf['matches']} Drive folders are called {_pf['name']}; using the one that already holds runs")
folder = drive.files().get(fileId=DRIVE_FOLDER_ID, fields="name", supportsAllDrives=True).execute()
print(f"✓ Google connected. Results will go into the Drive folder: {folder['name']}")
r = requests.get("https://arctic-shift.photon-reddit.com/api/subreddits/search",
                 params={"subreddit": "schizophrenia", "limit": 1}, timeout=60)
r.raise_for_status()
meta = (r.json().get("data") or [{}])[0].get("_meta", {})
print(f"✓ Arctic Shift archive reachable (r/schizophrenia: {meta.get('num_posts', '?'):,} posts, "
      f"{meta.get('num_comments', '?'):,} comments in the archive)")
_own_key = False
try:
    from google.colab import userdata as _ud
    _own_key = bool(_ud.get("GEMINI_API_KEY"))
except Exception:  # noqa: BLE001
    pass
if not USE_AI_JUDGE:
    print("– Gemini judging is switched off (collecting only)")
elif _own_key:
    print("✓ Gemini judge: your own API key (Colab secret GEMINI_API_KEY)")
else:
    try:
        from google.colab import ai as _ai
        from corpus.judge import _pick_models
        _models = [str(m) for m in (_ai.list_models() or [])]
        _s, _c = _pick_models(_models)
        print("✓ Gemini judge: Colab's built-in " + (f"{_s} (+ {_c} re-grading)" if (_c and USE_PRO_CONFIRM) else (_s or "default model")))
    except Exception as _e:  # noqa: BLE001
        print("– Gemini judge not available here; diamonds will be a heuristic shortlist")
from corpus.long_run import pick_resume, resume_mode
from corpus.gexport import find_resumable
_mode = resume_mode(RESUME)
_r = pick_resume(drive, DRIVE_FOLDER_ID, _mode)
try:
    _latest = find_resumable(drive, DRIVE_FOLDER_ID, with_status=True)
except Exception:  # noqa: BLE001
    _latest = None
if _r:
    print(f"✓ Will CONTINUE {_r['folder_name']}" + (f" (it had reached {_r['last_save']})" if _r.get("last_save") else ""))
elif _latest and _mode == "auto":
    print(f"✓ Will start a NEW run ({_latest['folder_name']} finished, so there's nothing to resume)")
else:
    print("✓ Will start a NEW run")
"""

RUN = """
#@title 3 · Run (RUN_HOURS hours; don't tap ▶ again while it runs)
from corpus.long_run import run_long
from IPython.display import Markdown, display
settings = dict(DRIVE_FOLDER_ID=DRIVE_FOLDER_ID, RUN_HOURS=RUN_HOURS, RESUME=RESUME, USE_AI_JUDGE=USE_AI_JUDGE,
                USE_PRO_CONFIRM=USE_PRO_CONFIRM,
                JUDGE_WORKERS=JUDGE_WORKERS, CHECKPOINT_MINUTES=CHECKPOINT_MINUTES,
                SHEET_EVERY_MINUTES=SHEET_EVERY_MINUTES, SAVE_RESUME_DB=SAVE_RESUME_DB, MODE=MODE,
                EXTRA_ASK_SUBS=EXTRA_ASK_SUBS, FAMILY_SUBS=FAMILY_SUBS, LABELLED_SUBS=LABELLED_SUBS, TEST_SUBS=TEST_SUBS,
                MAX_ITEMS_PER_USER=MAX_ITEMS_PER_USER, KEYWORD_SEARCH=KEYWORD_SEARCH, START=START, END=END)
links = run_long(settings, drive, gc)
note = f"\\n\\n⚠️ Collection stopped early: `{links['error']}`. The Sheet holds what was collected." if links.get("error") else ""
dia = f"**{links.get('diamonds', 0):,} diamonds** · {links.get('nuggets', 0):,} strong nuggets · {links.get('judged', 0):,} posts judged"
display(Markdown(f"### ✅ Done: {dia}\\n**[Open the Google Sheet]({links['sheet']})** · [Run folder in Drive]({links['folder']}){note}"))
"""

AFTER = """
### While it runs, and after
- **status.txt** in the run folder gets a line at every save: items, diamonds, nuggets, how many posts Gemini has
  judged and which route is currently finding the most. It also gives the link to the live Sheet.
- **diamonds tab:** the best of the best, with Gemini's scores, stance (retrospective or current) and a one-line note.
  "awaiting check" means the fast model rated it highly and the strongest model hasn't re-graded it yet.
- **run_summary.md:** per-route yields, how well the learner predicts Gemini, and where the diamonds came from.
- **Cut off part-way?** Open this link again and tap ▶ on each box. With RESUME on "resume latest" it carries on in the same
  folder from the last save.
"""

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "name": OUT.name, "toc_visible": False},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": [md(INTRO, "intro"), code(SETTINGS, "settings"), code(INSTALL, "install"),
              code(CONNECT, "connect"), code(RUN, "run"), md(AFTER, "after")],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, package {len(PKG_B64) / 1024:.0f} KB base64)")
