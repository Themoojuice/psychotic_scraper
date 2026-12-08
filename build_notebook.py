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
# Psychosis / bipolar first-person corpus: {VERSION}, graded by Claude Haiku, with a live reader

Runs on its own for as many hours as you set, hunting for the best first-person accounts of psychosis and mania.
- **Diamonds:** the very best accounts, describing the subtle onset of symptoms or reflecting with deep insight on an
  episode. **Claude Haiku** grades them against a rubric (onset, insight, phenomenology, articulacy), tuned on your own
  blind grades. A score of 9–10 makes a diamond. A **stance** column says whether it looks back on an episode or
  describes an onset as it happened.
- **Nuggets:** retrospective accounts written with hindsight. **Short nuggets** are brief but dense ones.
  **Gold dust** is written from inside an episode.

**New in v13: the hidden-gem hunt** (this notebook is set up for it: 6 hours, free grading, just press Run all)
- **Looks where the other routes can't reach.** Everything else starts from the mental-health subreddits and spreads
  out. The hunt searches ~130 other subreddits for first-person disclosures ("my psychotic episode", "thought I was
  god", "manic episode", "involuntarily committed"...): science and academia, fringe physics, conspiracy and
  gangstalking, AI chatbots, spirituality and kundalini, drugs, confession, parenting and birth, creative, work and
  money, military and medicine. It also tries the same searches across all of Reddit at once, if the archive allows.
- **Follows the discloser home.** Anyone whose off-topic post reads as a first-person disclosure gets their whole
  posting history pulled next, because the long account is often somewhere else.
- **Guaranteed time.** HIDDEN_GEM_SHARE (0.3) of collecting goes to the hunt whatever the yield, because these posts
  are rare and the self-tuning would otherwise starve it. Most hits are chaff: that's expected, and the free grader
  plus a later paid pass sorts them.
- Hunt finds are marked in the exports (source hunt:offtopic, hunt:global, and hunt:writer for the histories).

**New in v12: free grading**
- **GRADER "free (learned)" costs nothing and calls no language model.** A small statistical model (word and
  character patterns, cue counts, boosted trees) learns from the grades Claude has already made and predicts a grade
  and severity for every ungraded strong nugget. Tested on 7,873 of Haiku's grades, it agreed with Haiku at 0.77
  (rank correlation; two different language models agree at about 0.6-0.75), and its top fifth held 95% of Haiku's
  diamonds. About 4 in 10 of its predicted diamonds were real diamonds and 3 in 4 at least near-diamonds, so treat
  them as a reading list rather than grades. Predicted rows are clearly marked in diamonds.csv ("predicted diamond (not graded)") and in the reader
  (dashed ≈ score). It can't grade from scratch: it needs a run that already has a few hundred real grades.
- **GRADE_TOP_SHARE: the cheap middle road.** With Claude still grading, 0.2 sends it only the learner's top fifth of
  candidates (plus a few random picks so the learner keeps learning): about 80% cheaper, and about 95% of the
  diamonds still get a real grade.
- **The learner itself got better** for every grader: it now also reads character patterns and predicts severity.

**New in v11: severe episodes first**
- **A new brief for the grader.** The archive's gold is the inside of severe episodes (frank psychosis or psychotic
  mania, often ending in hospital, police or involuntary care), recalled in detail afterwards, including what family,
  staff or records told the writer they said and did. Haiku now also grades **severity** (0-3); a mild experience
  (anxiety, intrusive thoughts, derealisation on its own, brief drug paranoia) scores 5 at most, however well written.
  The grader is re-tuned on this brief, and everything already graded is re-graded so the whole corpus is on it.
- **Collecting leans the same way.** New title searches (psych ward, sectioned, involuntary, psychotic break,
  catatonic, "don't remember"...) run first, and the shortlist favours posts describing severe episodes and recalled
  or relayed acute phases, and marks down mild-only material.
- **Reader:** a "Most severe" sort, and severity shown beside the other grades.
- **Spending:** re-grading the ~7,800 graded posts costs about US$1.40. If MAX_SPEND_USD stays at 5, that uses most
  of what's left and new finds late in the run may go ungraded; 8 covers both.

**New in v10.4**
- diamonds.csv and the reader keep the earlier (Gemini) grade beside Claude's, so you can see where they differ.
- The reader puts posts you've read at the bottom of every list ("Read ones last" in Filters switches it off).

**Fixed in v10.3**
- The stop-when-dry rule now looks back far enough to cover 20,000 new posts. Before, when collecting slowed to a
  few thousand posts a save, it could never fire.

**Fixed in v10.2**
- The calibration that lines Haiku's scores up with yours squashed them when agreement was weak (on your first 25
  grades a perfect 10 came out as 8.9, so no new diamonds were possible). It now only stretches or shifts the scale
  when Haiku and you agree reasonably, never caps it, and the next session repairs the scores already given (the
  raw grades were kept). Tuning also weighs your grades and the older ones by how much evidence each holds.

**Fixed in v10.1**
- v10.0 left Haiku's built-in "thinking" on with a short reply limit, so most replies were cut off before the grades
  (about 3 in 4 failed). Thinking is now off unless a prompt version asks for it, cut-off replies are retried once,
  and a prompt whose replies can't be read at least 80% of the time is never chosen. A test grading runs before
  anything goes in bulk. Whether brief thinking grades better is now one of the things tuning tests.

**What's new in v10**
- **Claude does the grading, through your own API key.** Haiku 5.5 costs about US$0.05 per million words-worth of
  tokens in bulk, so the whole backlog costs a few dollars, paid from the monthly API credits that come with Claude Max.
  Spending stops at MAX_SPEND_USD (US$5 unless you change it). Gemini is no longer used.
- **Tuned on your grades.** Your 25 blind grades from the reader (gold_grades.json in the run folder) are used to try
  several prompt versions; the one that agrees with you best is kept, and its scores are lined up with your scale.
  The comparison is saved as grader_tuning.md.
- **One scale.** Everything Gemini graded is re-graded (the old grade is kept alongside), and the best unjudged
  candidates are graded in bulk through Anthropic's half-price batch service, which carries over between sessions.
- **Knows when to stop.** Collecting ends early once new posts stop yielding strong nuggets (STOP_WHEN_DRY), and the
  rest of the session finishes the grading.

**One-time setup: your Anthropic API key (about 5 minutes)**
1. On claude.ai **in a web browser** (not the app): Settings → Billing → **API credits** → link a Claude Console
   organisation. Pick it carefully: you can't change the link yourself later. Credits can take a few days to appear.
2. At **platform.claude.com** (Claude Console, same login): API keys → **Create key**. Copy it. Don't paste it anywhere
   else, including into a chat.
3. Here in Colab: the **key icon** in the left bar (Secrets) → **Add new secret** → name `ANTHROPIC_API_KEY`, value: the
   key → switch on **Notebook access**.
Step 2 below makes one tiny test call (a fraction of a cent) and tells you whether the key and credits work.

**From v9.6**
- **A sharper learner.** The model that predicts the grade (and so decides what gets graded and whose writing to
  follow) blends a word model, the sub-scores and decision trees on the writing cues: three in four diamonds land in
  its top fifth.

**From v9.5**
- **Every account is tagged with topics** (voices, persecution, catatonia, insight and so on): a keyword_topics column in
  every tab and CSV, alongside Gemini's tags for the posts it judges, plus a **topics** tab counting each one.

**From v9.4**
- **Opens straight from GitHub,** so the link on the project page always runs the latest version.
- **Keeps adding to the same corpus by default:** RESUME now starts on "resume latest", so a new session carries on
  the last run instead of starting an empty one.
- **Finds your Drive folder by name** (Psych_scrape unless you change DRIVE_FOLDER_NAME), so no folder ID is needed.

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
1. Do the one-time key setup above. Leave the settings as they are (8 hours, carrying on the latest run) or change
   RUN_HOURS.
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
RUN_HOURS = 6  #@param {{type:"slider", min:0.5, max:12, step:0.5}}
RESUME = "resume latest"  #@param ["resume latest", "new run", "auto"]
USE_AI_JUDGE = True  #@param {{type:"boolean"}}
GRADER = "free (learned)"  #@param ["free (learned)", "claude haiku", "colab gemini", "none"]
GRADE_TOP_SHARE = 1.0  #@param {{type:"slider", min:0.05, max:1, step:0.05}}
MAX_SPEND_USD = 5.0  #@param {{type:"number"}}
TUNE_GRADER = "auto"  #@param ["auto", "always", "never"]
BULK_GRADE_LIMIT = 25000  #@param {{type:"integer"}}
REGRADE_OLD = True  #@param {{type:"boolean"}}
STOP_WHEN_DRY = 0  #@param {{type:"integer"}}
HIDDEN_GEM_SHARE = 0.3  #@param {{type:"slider", min:0, max:0.9, step:0.05}}
HUNT_SUBS = ""  #@param {{type:"string"}}
USE_PRO_CONFIRM = False  #@param {{type:"boolean"}}
JUDGE_WORKERS = 3  #@param {{type:"integer"}}
CHECKPOINT_MINUTES = 15  #@param {{type:"integer"}}
SHEET_EVERY_MINUTES = 60  #@param {{type:"integer"}}
SAVE_RESUME_DB = True  #@param {{type:"boolean"}}
MODE = "quality first"  #@param ["quality first", "balanced"]
EXTRA_ASK_SUBS = "AskReddit, NoStupidQuestions, TooAfraidToAsk, AskMen, AskWomen, AskOldPeople, AskUK"  #@param {{type:"string"}}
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
#@markdown **GRADER**: "claude haiku" uses your Colab secret ANTHROPIC_API_KEY (see the setup above). "free (learned)" uses no language model and costs nothing: it predicts grades from the ones Claude already made. "colab gemini" is the old v9 judge.<br>
#@markdown **GRADE_TOP_SHARE**: claude haiku only: 1 grades every candidate; 0.2 grades only the learner's top fifth (about 80% cheaper, about 95% of diamonds still graded).<br>
#@markdown **MAX_SPEND_USD**: the most Claude may spend on this run, across all its sessions. US$5 grades roughly 40,000 posts.<br>
#@markdown **TUNE_GRADER**: "auto" re-tunes whenever there are more of your grades than last time (10-30 min, about US$0.50).<br>
#@markdown **BULK_GRADE_LIMIT**: the most posts sent in bulk per session (re-grades first, then the most promising candidates).<br>
#@markdown **REGRADE_OLD**: re-grade everything Gemini graded, so the whole corpus is on one scale (the old grade is kept).<br>
#@markdown **STOP_WHEN_DRY**: stop collecting when fewer than this many strong nuggets turn up per 10,000 new posts (over about an hour); 0 never stops early (best with the hunt, whose off-topic hits are mostly chaff).<br>
#@markdown **HIDDEN_GEM_SHARE**: share of collecting spent hunting for first-person accounts outside the mental-health subreddits (science, fringe physics, AI chatbots, spirituality, confession, parenting and ~120 more); 0 turns it off.<br>
#@markdown **HUNT_SUBS**: extra off-topic subreddits to hunt in first, comma-separated (optional).<br>
#@markdown **JUDGE_WORKERS**: how many gradings run at once alongside the downloads.<br>
#@markdown **USE_PRO_CONFIRM**: colab gemini only: also re-grade 7+ posts with Gemini Pro.<br>
#@markdown **SAVE_RESUME_DB**: saves the working database (real usernames) to a private subfolder so a run can resume.
"""

INSTALL = f"""
#@title 1 · Install (about 30 seconds)
import base64, io, subprocess, sys, zipfile, pathlib
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "duckdb>=1.1", "zstandard", "gspread>=5", "google-genai", "anthropic>=0.40"], check=True)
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
for _k, _v in dict(DRIVE_FOLDER_NAME="Psych_scrape", DRIVE_FOLDER_ID="{FOLDER_ID}", RUN_HOURS=6, RESUME="resume latest", USE_AI_JUDGE=True, USE_PRO_CONFIRM=False, JUDGE_WORKERS=3,
                   GRADER="free (learned)", GRADE_TOP_SHARE=1.0, MAX_SPEND_USD=5.0, TUNE_GRADER="auto", BULK_GRADE_LIMIT=25000,
                   REGRADE_OLD=True, STOP_WHEN_DRY=0, HIDDEN_GEM_SHARE=0.3, HUNT_SUBS="",
                   CHECKPOINT_MINUTES=15, SHEET_EVERY_MINUTES=60, SAVE_RESUME_DB=True, MODE="quality first",
                   EXTRA_ASK_SUBS="AskReddit, NoStupidQuestions, TooAfraidToAsk, AskMen, AskWomen, AskOldPeople, AskUK",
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
if not USE_AI_JUDGE or str(GRADER).startswith("none"):
    print("– Grading is switched off (collecting only)")
elif str(GRADER).startswith("free"):
    print("✓ Free grading: no language model and no cost. Grades are predicted from the ones Claude already made\n"
          "  (they show as 'predicted' in diamonds.csv and the reader)")
elif str(GRADER).startswith("claude"):
    from corpus import claude_grader as _cg
    _key = _cg.api_key()
    if not _key:
        print("✗ No ANTHROPIC_API_KEY in Colab's secrets (or notebook access is off). Collecting will run, but nothing\\n"
              "  gets graded. Do the one-time key setup at the top, then run this box again.")
    else:
        try:
            _m = _cg.make_client(_key).messages.create(model=_cg.MODEL, max_tokens=5,
                                                      messages=[{"role": "user", "content": "Reply with the word OK"}])
            print(f"✓ Claude grader: key works ({_cg.MODEL} replied); spending capped at US${float(MAX_SPEND_USD):.2f}")
        except Exception as _e:  # noqa: BLE001
            _t = str(_e)
            if "credit balance" in _t.lower():
                print("✗ The key works but its Console organisation has no credits yet. Claim the Max plan's API credits\\n"
                      "  (claude.ai in a browser → Settings → Billing → API credits; they can take a few days to arrive).")
            elif "authentication" in _t.lower() or "x-api-key" in _t.lower() or "401" in _t:
                print("✗ Anthropic didn't accept the key. Make a new one at platform.claude.com → API keys and save it\\n"
                      "  again as the secret ANTHROPIC_API_KEY.")
            else:
                print(f"✗ Claude test call failed: {_t[:200]}")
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
    if str(GRADER).startswith("claude"):
        from corpus.gexport import list_children as _lc
        _gold = [f for f in _lc(drive, _r["folder_id"], "gold_grades.json") if f["name"] == "gold_grades.json"]
        _conf = [f for f in _lc(drive, _r["folder_id"], "grader_config.json") if f["name"] == "grader_config.json"]
        print("✓ Your blind grades are in the run folder: the grader tunes on them" if _gold else
              "– Your blind grades aren't in the run folder yet: it tunes on the older grades for now, and re-tunes\\n"
              "  next session once they're there (finish grading in the reader, then tell Claude)")
        if _conf:
            print("  (a tuned grader from an earlier session is there too)")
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
                USE_PRO_CONFIRM=USE_PRO_CONFIRM, GRADER=GRADER, GRADE_TOP_SHARE=GRADE_TOP_SHARE,
                MAX_SPEND_USD=MAX_SPEND_USD, TUNE_GRADER=TUNE_GRADER,
                BULK_GRADE_LIMIT=BULK_GRADE_LIMIT, REGRADE_OLD=REGRADE_OLD, STOP_WHEN_DRY=STOP_WHEN_DRY,
                HIDDEN_GEM_SHARE=HIDDEN_GEM_SHARE, HUNT_SUBS=HUNT_SUBS,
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
- **status.txt** in the run folder gets a line at every save: items, diamonds, nuggets, how many posts have been
  graded, what Claude has cost so far, how many posts are waiting in Claude batches, and which route is finding the
  most. It also gives the link to the live Sheet. The reader page shows its latest line.
- **grader_tuning.md:** how each prompt version agreed with your grades and with the older ones, and which was kept.
- **diamonds tab:** the best of the best, with the grades, stance (retrospective or current) and a one-line note.
- **run_summary.md:** per-route yields, how well the learner predicts the grades, and where the diamonds came from.
- **Cut off part-way?** Open this link again and tap ▶ on each box. With RESUME on "resume latest" it carries on in the
  same folder from the last save, and collects any Claude batches that finished in the meantime.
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
