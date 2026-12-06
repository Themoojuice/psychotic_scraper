# psychotic_scraper

Builds a corpus of first-person writing by people with psychosis or bipolar disorder, from the
[Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) Reddit archive, and grades it:

- **Diamonds:** accounts of a subtle onset, or deeply insightful looking back on an episode (graded 9–10 by Claude Haiku, tuned on the owner's blind grades; v9 used Gemini)
- **Nuggets:** retrospective accounts written with hindsight; **short nuggets** are brief but dense
- **Gold dust:** written from inside an active episode
- **Family accounts:** relatives and partners describing someone else's episode (collateral history)

**Project page:** https://themoojuice.github.io/psychotic_scraper/ — links to the reader and to a scrape session.

## No data in this repository

The repository is public, so it holds code only. Every run saves to the owner's Google Drive (folder
`Psych_scrape`), with usernames replaced by keyed hashes. Verbatim text is still searchable back to its
author: paraphrase before sharing, and get ethics approval before publishing anything built from it.
Each run's `_private` folder holds real usernames and must not be shared. `.gitignore` blocks databases,
exports, CSVs and reader files so they can't be committed by accident.

## Layout

| Path | What it is |
|---|---|
| `notebooks/psychosis_corpus_colab.ipynb` | The Colab notebook. Self-contained: the `corpus` package is embedded in it |
| `corpus/` | The package: sources (Arctic Shift), lanes and learner (what to fetch next), claude_grader (Haiku grading, tuning, batches), judge (rubric), exports |
| `docs/` | GitHub Pages site: the launcher (`index.html`) and a copy of the reader (`reader/`) |
| `tests/` | `python -m pytest tests -q` |
| `docs/learner.md` | How the learner that predicts the grade was chosen, with its test results |
| `build_notebook.py` | Rebuilds the notebook after changing `corpus/` |

## Running a scrape session (Google Colab, nothing to install)

[Open the notebook in Colab](https://colab.research.google.com/github/Themoojuice/psychotic_scraper/blob/main/notebooks/psychosis_corpus_colab.ipynb),
choose **Run anyway** if warned, and tap ▶ on each box from the top. It finds the `Psych_scrape` folder in your
Drive by name (or makes it), carries on the latest run for `RUN_HOURS` hours, saves every 15 minutes, and
refreshes a Google Sheet hourly. Each save also writes `browser_manifest.json` and `browser_NN.json`, which the
reader picks up.

The link always opens the notebook on `main`, so pushing a rebuilt notebook updates every future session.

## Grading (v10)

Grading uses Claude Haiku 5.5 through the owner's own Anthropic API key, saved as the Colab secret
`ANTHROPIC_API_KEY` (never in the notebook or the repository). Spending is capped by `MAX_SPEND_USD`.

1. **Gold grades.** The reader's grading view shows a fixed set of posts (`grading_set.json` in the run folder) to
   grade blind. Those grades go to `gold_grades.json` in the same folder.
2. **Tuning.** At the start of a session, several prompt versions (rubric wording, worked examples taken from the
   gold grades, evidence-first replies, averaging three samples) are scored against the gold grades not used as
   examples, and against older grades. The best is kept, with a calibration line onto the owner's scale
   (`grader_config.json`, `grader_tuning.md`).
3. **Bulk.** Older grades and the most promising unjudged candidates go through the Message Batches API (half price).
   Batch ids live in the run database, so the next session collects batches that finish after a session ends.
4. **Live.** New candidates found during the session are graded as they turn up.

## The reader

`docs/reader/index.html` is the same page as the Claude artifact, with three ways in:
- **In Claude:** reads the reader files from Google Drive through the viewer's own Drive connector; stars, hidden and
  read stories sync through the artifact's private store.
- **Anywhere else, with Google sign-in:** set `GOOGLE_CLIENT_ID` in the page (an OAuth client ID from Google Cloud,
  not a secret; JavaScript origin `https://themoojuice.github.io`). It asks for read-only Drive access plus Drive's
  private app folder, where it keeps stars, hidden and read stories (`curation.json`, invisible in Drive). While the
  Google Cloud app is in testing mode, only accounts added as test users can sign in.
- **Files from your device:** `browser_*.json` or the run CSVs.

Both online routes also read the run's `status.txt` and show whether the scraper is running, finished or stopped.

## Changing the code

```bash
pip install -r requirements.txt
python -m pytest tests -q
python build_notebook.py "" notebooks/psychosis_corpus_colab.ipynb   # "" = find the Drive folder by name
```

Bump `VERSION` in `corpus/long_run.py` when behaviour changes; the notebook and every run's status file show it.

## Command line (the original batch pipeline)

The package also runs locally as a staged pipeline: seed subreddits, label first-person diagnosis disclosures,
pull those users' histories, and export a longitudinal timeline. Subreddit membership is never used as a label;
carers are logged separately, and questions, hedges, negations and misdiagnoses are excluded.

### Setup (Windows, Anaconda Prompt)

```bat
cd %USERPROFILE%\Tools\psychotic_scraper
conda create -n corpus python=3.11 -y
conda activate corpus
pip install -r requirements.txt
python -m pytest tests -q          :: every test should pass
```

Keep this folder **out of OneDrive** (Documents and Desktop are often synced). `data\_private\`
holds raw usernames.

### Run

```bat
python -m corpus check-subs                       :: confirms the seed subreddits exist
python -m corpus seed                             :: backend from config.yaml (default: local)
python -m corpus label
python -m corpus histories --max-authors 300      :: pilot; 0 = everyone
python -m corpus label
python -m corpus export
python -m corpus status
```

Every stage can be resumed. Ctrl-C at any point, then re-run the same command to carry on.

### Choosing a data route

| Stage | Backend | Use when | Cost |
|---|---|---|---|
| seed | `local` (default) | You've downloaded per-subreddit dump files | Cheapest. Files go in `data\raw\` (`.zst`, `.jsonl`, `.ndjson`) |
| seed | `api` | No dumps, moderate subreddits | ~1 request/s × 100 items. Big subs like r/bipolar take many hours |
| seed | `hf` | Last resort | Downloads **every** Reddit shard in the date range (whole-site monthly files, ~200 MB each) |
| histories | `api` | Pilot of a few hundred users | Hours, not days. `max_items_per_author` caps prolific accounts |
| histories | `hf` | Everyone, at scale | One pass over all shards in range: an overnight-or-longer job on home internet |

**Where to get per-subreddit files for `seed --backend local`:**
- Arctic Shift's download tool (`https://arctic-shift.photon-reddit.com/download-tool`) handles
  single subreddits and users.
- Academic Torrents has per-subreddit packs of the dumps (search "subreddit comments submissions").
  I haven't checked the current version.

File names need to contain `comments` or `submissions`/`posts` (e.g. `schizophrenia_comments.zst`).
If they don't, the type is inferred from the fields.

**About the Hugging Face mirror.** Its own README says it is incomplete (205 of 488 month-type
pairs as of 25 March 2026) and only partitioned by month. You can't download one subreddit.
The `hf` backend tries `open-index/arctic` first, then `Dk587/arctic` (which says it duplicates
the former). To reuse a snapshot you've already downloaded, set `hf.local_snapshot_dir`.

**Be polite to the API.** Arctic Shift is a free, one-person service whose docs say to use the
dumps for massive jobs. Leave `delay_seconds` at 1 or higher.

### Validate before you trust the labels

`exports\review_sample.csv` holds about 200 random disclosures, stratified by confidence. Mark
each one y/n and calculate precision per tier. On the hand-written test set in
`tests/test_labeller.py` the regex labeller scores 18/18 positives and 19/19 negatives.
Real Reddit text will do worse.

### Outputs (`data\exports\`)

See `README_exports.md`, which is written alongside them. In short:
- `users.csv` — one row per labelled user (groups, latest group, confidence counts, first disclosure date)
- `timeline.parquet` — every item per user, time-ordered, with `days_from_first_disclosure`
- `quote_bank.md` — experiential passages for teaching. **Paraphrase before use**
- `unlabelled_test.parquet` — r/Gangstalking and similar posters who never self-disclose, as a held-out set

### Ethics and privacy

- Usernames and Reddit IDs are replaced with keyed hashes in every export. The key is
  `data\_private\secret.key`.
- Verbatim text is still searchable back to its author. Paraphrase or composite in anything
  shown to others.
- Get approval from a human research ethics committee before publishing or presenting research
  from this. Diagnosis disclosures linked to usernames count as health information. Talk to your research
  governance office if it'll be done as a Queensland Health employee.

### Known limits

- Detects English-language disclosures only. Implicit disclosures ("since my first hospitalisation…")
  are missed by design.
- Bipolar-I detection needs "bipolar 1", "type 1" or "bipolar I" followed by punctuation or common words.
- `max_items_per_author` truncates the oldest-first history at the cap.
- Reddit plans to close public API access in March 2027. Arctic Shift's live ingestion may be
  affected, but the existing dumps won't be.

### Obvious next steps

1. Matched controls: users active in the same months who never post in mental-health subs.
2. Per-user monthly features (pronoun use, lexical diversity, posting-hour entropy, topic drift)
   built from `timeline.parquet`, to feed the detector.
