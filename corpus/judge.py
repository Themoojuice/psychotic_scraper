"""Diamond judge: a language model grades accounts against a fixed rubric.

In Colab it uses google.colab.ai (Gemini, no API key). v8:
  - two stages when two models are offered: a fast model screens, the strongest model re-grades anything the
    screen scores 7+ (so every diamond is graded by the best model)
  - JudgePool runs the calls on background threads while the archive downloads carry on; if threads misbehave
    in Colab it falls back to judging between downloads (which mostly overlaps the archive's pacing anyway)
  - repeated failures (quota, outages) pause the judge for a while instead of switching it off for good
Anywhere without a judge, diamonds fall back to the heuristic shortlist.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from time import monotonic as _real_monotonic

from .store import Store

RUBRIC = """You are rating first-person Reddit accounts of psychosis or mania for a psychiatry teaching archive.
Score how exceptional this account is as a window into lived experience, on four criteria:
- ONSET (0-3): describes the subtle, early, insidious onset (the first changes in perception, meaning, sleep, mood or thinking, before it was obvious).
- INSIGHT (0-3): reflects with hindsight on what was happening in their mind, why it felt real, and how insight returned.
- PHENOMENOLOGY (0-3): concrete, specific detail of what it was like from the inside.
- ARTICULACY (0-3): clear, vivid, memorable writing.
Then give SCORE (1-10) overall. 10 means among the very best accounts of its kind you have read: nothing better exists.
Score 1-3 if it is not the writer's own retrospective account of their own psychosis or mania (for example a carer,
a question, an active episode without hindsight, or general discussion).
STANCE: "retrospective" (looking back on an episode that has passed), "current" (describing what is happening to
them now, e.g. an onset under way), "mixed", or "other" (not the writer's own experience).
TOPICS: every one the account describes in some detail, from this list only: voices (hallucinations of any sense),
persecution, reference (special meaning, signs, messages), grandiosity (incl. mania), thought (insertion, broadcast,
withdrawal, mind-reading), passivity (being controlled), religious, unreality (derealisation, depersonalisation),
catatonia, negative (negative symptoms), disorganised, substance (drug-linked), perinatal, prodrome (early warning
signs), suicidality (incl. self-harm), insight (insight returning, recovery), treatment (medication, therapy), hospital
(admission, police, involuntary care).
Reply with JSON only, no other text:
{"score": n, "onset": n, "insight": n, "phenomenology": n, "articulacy": n, "stance": "...", "topics": ["..."], "note": "under 15 words on what makes it stand out"}

ACCOUNT:
"""
STANCES = ("retrospective", "current", "mixed", "other")
TOPICS = ("voices", "persecution", "reference", "grandiosity", "thought", "passivity", "religious", "unreality",
          "catatonia", "negative", "disorganised", "substance", "perinatal", "prodrome", "suicidality", "insight",
          "treatment", "hospital")
CONFIRM_AT = 7.0        # screen score that sends an account to the stronger model


def parse_judgment(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            d = json.loads(re.sub(r",\s*}", "}", m.group(0).replace("'", '"')))
        except json.JSONDecodeError:
            return None
    if not isinstance(d, dict):
        return None
    try:
        out = {k: float(d.get(k, 0) or 0) for k in ("score", "onset", "insight", "phenomenology", "articulacy")}
    except (TypeError, ValueError):
        return None
    if not 1 <= out["score"] <= 10:
        return None
    st = str(d.get("stance", "") or "").strip().lower()
    out["stance"] = next((s for s in STANCES if st.startswith(s)), "")
    tp = d.get("topics") or []
    if isinstance(tp, str):
        tp = re.split(r"[,;/]\s*", tp)
    out["topics"] = [t for t in dict.fromkeys(str(x).strip().lower() for x in tp if x) if t in TOPICS]
    out["note"] = str(d.get("note", ""))[:200]
    try:            # v11 rubrics also grade how severe the state was (0-3)
        sv = d.get("severity")
        out["severity"] = None if sv in (None, "") else max(0.0, min(3.0, float(sv)))
    except (TypeError, ValueError):
        out["severity"] = None
    return out


def _pick_models(models: list[str]) -> tuple[str | None, str | None]:
    """(screen, confirm): fast non-lite flash to screen, pro to confirm; one model means one stage."""
    pro = [m for m in models if "pro" in m.lower()]
    flash = [m for m in models if "flash" in m.lower() and "lite" not in m.lower()]
    best = (pro or flash or models or [None])[0]
    fast = (flash or [None])[0]
    if fast and best and fast != best:
        return fast, best
    return best, None


class Judge:
    def __init__(self, generate=None, model: str | None = None, log=print, max_chars: int = 7000,
                 confirm_generate=None, confirm_model: str | None = None, pause_seconds: float = 600.0,
                 retry_sleep: float = 3.0, use_confirm: bool = True):
        """`generate(prompt) -> str` screens; optional `confirm_generate` re-grades screen scores >= CONFIRM_AT.
        With neither given, tries google.colab.ai."""
        self.log, self.max_chars = log, max_chars
        self.model = model or ""
        self.confirm_model = confirm_model or ""
        self.generate = generate
        self.confirm_generate = confirm_generate
        self.enabled = True
        self.calls = 0
        self.successes = 0
        self.failures = 0               # consecutive
        self.pauses = 0
        self.paused_until = 0.0
        self.pause_seconds = pause_seconds
        self.retry_sleep = retry_sleep
        self.quota_pauses = 0
        self._lock = threading.Lock()
        if self.generate is None:
            own = self._api_key_generate()
            if own is not None:
                self.generate, self.confirm_generate = own, None
            else:
                self.generate, self.confirm_generate = self._colab_generate()
                if not use_confirm and self.confirm_generate is not None:
                    # the Pro model costs many times more per post and used up Colab's allowance within an hour
                    self.confirm_generate, self.confirm_model = None, ""

    @property
    def has_confirm(self) -> bool:
        return self.confirm_generate is not None

    def available(self) -> bool:
        return self.enabled and self.generate is not None and _real_monotonic() >= self.paused_until

    def describe(self) -> str:
        return f"{self.model} (screen) + {self.confirm_model} (confirm)" if self.has_confirm else (self.model or "?")

    def _api_key_generate(self):
        """The user's own Gemini API key, if they saved one as the Colab secret GEMINI_API_KEY: the official,
        pay-as-you-go route for programmatic use, independent of Colab's built-in allowance."""
        try:
            from google.colab import userdata  # type: ignore
            key = userdata.get("GEMINI_API_KEY")
        except Exception:  # noqa: BLE001 — no secret saved (or access not granted): use Colab's built-in models
            return None
        if not key:
            return None
        try:
            from google import genai  # type: ignore
            client = genai.Client(api_key=key)
        except Exception as e:  # noqa: BLE001
            self.log(f"  GEMINI_API_KEY found but the Gemini library couldn't start ({str(e)[:80]}); using Colab's models")
            return None
        names = []
        try:
            for m in client.models.list():
                nm = str(getattr(m, "name", "") or "")
                acts = getattr(m, "supported_actions", None) or []
                if ("flash" in nm and "lite" not in nm and (not acts or "generateContent" in acts)
                        and not any(x in nm for x in ("image", "tts", "live", "audio", "embedding", "exp"))):
                    names.append(nm)
        except Exception as e:  # noqa: BLE001
            self.log(f"  couldn't list Gemini models with your key ({str(e)[:80]}); using Colab's models")
            return None
        model = max(names, key=_version) if names else "gemini-2.5-flash"

        def gen(prompt: str) -> str:
            r = client.models.generate_content(model=model, contents=prompt)
            return getattr(r, "text", None) or ""
        self.model = model.replace("models/", "") + " (your API key)"
        return gen

    def _colab_generate(self):
        try:
            from google.colab import ai  # type: ignore
        except Exception:  # noqa: BLE001
            self.enabled = False
            return None, None
        try:
            models = [str(m) for m in (ai.list_models() or [])]
        except Exception:  # noqa: BLE001
            models = []
        screen, confirm = _pick_models(models)

        def make(model):
            state = {"use_model": bool(model)}

            def gen(prompt: str) -> str:
                if state["use_model"]:
                    for kw in ("model_name", "model"):
                        try:
                            return ai.generate_text(prompt, **{kw: model})
                        except TypeError:
                            continue
                        except Exception as e:  # noqa: BLE001
                            if _transient(e):
                                raise
                            break       # model refused outright: fall back to Colab's default
                    state["use_model"] = False
                return ai.generate_text(prompt)
            return gen

        self.model = screen or "default"
        self.confirm_model = confirm or ""
        return make(screen), (make(confirm) if confirm else None)

    def rate(self, text: str, stage: str = "screen") -> dict | None:
        if not self.available():
            return None
        gen = self.confirm_generate if (stage == "confirm" and self.confirm_generate) else self.generate
        prompt = RUBRIC + (text or "")[: self.max_chars]
        for attempt in range(2):
            try:
                with self._lock:
                    self.calls += 1
                reply = gen(prompt)
                reply = reply if isinstance(reply, str) else getattr(reply, "text", str(reply))
                d = parse_judgment(reply)
                if d:
                    with self._lock:
                        self.failures = 0
                        self.successes += 1
                    d["model"] = self.confirm_model if gen is self.confirm_generate and self.confirm_model else self.model
                    return d
            except Exception as e:  # noqa: BLE001
                if _quota(e):
                    if gen is self.confirm_generate and self.confirm_generate is not None:
                        # the stronger model costs most: give it up and keep the budget for screening
                        self.log(f"  {self.confirm_model} has hit Colab's AI usage limit; "
                                 f"carrying on with {self.model} only")
                        self.confirm_generate = None
                        return None
                    self._quota_pause(e)
                    return None
                self.log(f"  judge call failed ({str(e)[:120]})")
                time.sleep(self.retry_sleep * (attempt + 1))
        self._failed()
        return None

    def _quota_pause(self, e: Exception) -> None:
        """Colab's AI budget is used up: wait progressively longer (15 min, 30, 60, then hourly) rather than
        retrying every few minutes and logging hundreds of failures."""
        with self._lock:
            if _real_monotonic() < self.paused_until:
                return
            self.quota_pauses += 1
            mins = min(60, 15 * 2 ** (self.quota_pauses - 1))
            self.paused_until = _real_monotonic() + mins * 60 * (self.pause_seconds / 600.0)
            self.log(f"  judge: Colab's AI usage limit reached ({str(e)[:120]}); trying again in {mins} min "
                     "— collecting carries on")

    def _failed(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures < 6:
                return
            self.failures = 0
            self.pauses += 1
            if self.successes == 0 and self.pauses >= 3:
                self.enabled = False
                self.log("  judge keeps failing; switching it off (diamonds fall back to the heuristic shortlist)")
                return
            self.paused_until = _real_monotonic() + self.pause_seconds
            self.log(f"  judge failing repeatedly; pausing it for {self.pause_seconds / 60:.0f} min")


def _version(name: str) -> tuple:
    m = re.search(r"(\d+(?:\.\d+)?)", name)
    return (float(m.group(1)) if m else 0.0, "preview" not in name, name)


def _quota(e: Exception) -> bool:
    s = str(e).lower()
    return ("estimated" in s and ("cost" in s or "max" in s or "quota" in s)) or "exceeds your available quota" in s \
        or "usage limit" in s


def _transient(e: Exception) -> bool:
    s = str(e).lower()
    return any(t in s for t in ("429", "quota", "rate", "timeout", "timed out", "503", "unavailable", "overloaded"))


class JudgePool:
    """Runs judge calls on daemon threads. Never touches the database: the caller drains results with poll().

    If calls hang (no result for `stall_seconds`) or every threaded call fails before any succeeds, the pool
    switches to synchronous mode (`threaded` False) and the caller judges between downloads instead."""

    def __init__(self, judge: Judge, workers: int = 2, log=print, stall_seconds: float = 300.0):
        self.judge, self.log = judge, log
        self.workers = max(0, int(workers))
        self.threaded = self.workers > 0 and judge.available()
        self.stall_seconds = stall_seconds
        self.req: queue.Queue = queue.Queue()
        self.res: queue.Queue = queue.Queue()
        self.inflight = 0
        self.last_progress = _real_monotonic()
        self.thread_ok = 0
        self.thread_fail = 0
        self.done = 0
        if self.threaded:
            for _ in range(self.workers):
                threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        while True:
            job = self.req.get()
            if job is None:
                return
            item, stage = job
            try:
                r = self.judge.rate(item["judge_text"], stage=stage)
            except Exception:  # noqa: BLE001
                r = None
            self.res.put((item, stage, r))

    def free(self) -> int:
        if not self.threaded or not self.judge.available():
            return 0
        return max(0, self.workers - self.inflight)

    def submit(self, item: dict, stage: str = "screen") -> None:
        self.inflight += 1
        self.req.put((item, stage))

    def poll(self) -> list[tuple[dict, str, dict | None]]:
        out = []
        while True:
            try:
                out.append(self.res.get_nowait())
            except queue.Empty:
                break
        if out:
            self.inflight -= len(out)
            self.last_progress = _real_monotonic()
            self.done += len(out)
            ok = sum(1 for _, _, r in out if r)
            self.thread_ok += ok
            self.thread_fail += len(out) - ok
            if self.threaded and self.thread_ok == 0 and self.thread_fail >= 3:
                self.log("  judge doesn't work on background threads here; judging between downloads instead")
                self._to_sync()
        elif self.threaded and self.inflight and _real_monotonic() - self.last_progress > self.stall_seconds:
            self.log(f"  judge stalled ({self.inflight} calls with no reply for {self.stall_seconds / 60:.0f} min); "
                     "judging between downloads instead")
            self._to_sync()
            out.extend(self._abandon())
        return out

    def _to_sync(self) -> None:
        self.threaded = False
        for _ in range(self.workers):
            self.req.put(None)

    def _abandon(self) -> list:
        """Hand back items still queued (not yet started) so they can be judged synchronously later."""
        back = []
        while True:
            try:
                job = self.req.get_nowait()
            except queue.Empty:
                break
            if job is not None:
                back.append((job[0], job[1], None))
        self.inflight = 0
        return back

    def wait(self, seconds: float) -> list:
        """Collect results for up to `seconds` (real time) — used when the run is wrapping up."""
        out, end = [], _real_monotonic() + seconds
        while self.threaded and self.inflight > 0 and _real_monotonic() < end:
            out.extend(self.poll())
            time.sleep(0.2)
        return out + self.poll()


def store_judgment(store: Store, item: dict, r: dict, stage: str, screen_score: float | None = None) -> None:
    """Insert or replace a post's grades. When a different model re-grades a post (v10: Claude re-grading Gemini's
    grades), the earlier grade is kept in prev_score / prev_model."""
    old = store.con.execute("SELECT score, model, prev_score, prev_model FROM judgments WHERE kind = ? AND id = ?",
                            [item["kind"], item["id"]]).fetchall()
    prev_s = prev_m = None
    if old:
        s0, m0, ps0, pm0 = old[0]
        fam = lambda m: (m or "").split(" ")[0]
        if fam(m0) != fam(r.get("model", "")):
            prev_s, prev_m = s0, m0
        else:
            prev_s, prev_m = ps0, pm0
    store.con.execute(
        "INSERT OR REPLACE INTO judgments (kind, id, score, onset, insight, phenomenology, articulacy, note, model, "
        "stance, stage, screen_score, topics, prev_score, prev_model, raw_score, severity) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [item["kind"], item["id"], r["score"], r["onset"], r["insight"], r["phenomenology"], r["articulacy"],
         r["note"], r.get("model", ""), r.get("stance", ""), stage,
         screen_score if screen_score is not None else r["score"], ",".join(r.get("topics") or []),
         prev_s, prev_m, r.get("raw_score"), r.get("severity")])


def judge_candidates(store: Store, judge: Judge, candidates: list[dict], limit: int, deadline: float | None = None,
                     scrub=lambda t: t, log=print) -> int:
    """Synchronous judging of up to `limit` not-yet-judged candidates (best diamond_pre first)."""
    if not judge.available() or limit <= 0:
        return 0
    done = {(k, i) for k, i in store.con.execute("SELECT kind, id FROM judgments").fetchall()}
    n = 0
    for d in sorted(candidates, key=lambda d: -d.get("diamond_pre", 0)):
        if n >= limit or (deadline is not None and time.monotonic() > deadline) or not judge.available():
            break
        if (d["kind"], d["id"]) in done or not d.get("text"):
            continue
        r = judge.rate(scrub(d["text"]))
        if r is None:
            continue
        stage, screen = "screen", r["score"]
        if judge.has_confirm and r["score"] >= CONFIRM_AT:
            c = judge.rate(scrub(d["text"]), stage="confirm")
            if c:
                r, stage = c, "confirm"
        store_judgment(store, d, r, stage, screen)
        n += 1
    if n:
        top = store.con.execute("SELECT count(*) FILTER (WHERE score >= 9), count(*) FROM judgments").fetchall()[0]
        log(f"  judged {n} more posts ({top[0]} diamonds of {top[1]} judged so far)")
    return n
