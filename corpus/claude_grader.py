"""v10 grader: Claude Haiku grades accounts against the rubric, tuned on Brendan's own blind grades.

Why: Colab's built-in Gemini allowance ran dry and Gemini is off the table. Claude Haiku 5.5 costs about
US$0.10 per million input tokens ($0.05 through the Message Batches API), so grading tens of thousands of posts
costs a few dollars, drawn from the API credits that come with a Claude Max plan.

Three parts:
  Grader     one post -> grades (score, four subscores, stance, topics, note), through the Anthropic API,
             with the rubric and worked examples cached as the system prompt; tracks spend against a cap
  tune()     tries a handful of prompt variants against Brendan's grades (gold) and the old Gemini grades
             (silver), keeps the one that agrees best, and fits a calibration line onto his scale
  Backlog    the bulk job: re-grades everything Gemini graded and the best unjudged candidates through the
             Message Batches API (half price), resumable across Colab sessions
ClaudeJudge plugs a Grader into the v8 engine's live judging, in place of Gemini.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .judge import RUBRIC as RUBRIC_V9, Judge, parse_judgment
from .store import Store

MODEL = "claude-haiku-5-5"
# US$ per million tokens, from platform.claude.com/docs/en/about-claude/pricing (checked 6 Dec 2026) for prompts
# under 100k tokens. The Batches API halves input and output.
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_write": 0.125, "cache_read": 0.01},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_write": 2.5, "cache_read": 0.2},
    "claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_write": 5.0, "cache_read": 0.4},
}
MAX_CHARS = 7000            # of each account sent to the grader (about 1,800 tokens)
ANCHOR_CHARS = 2600         # of each worked example in the system prompt

TOPIC_LIST = """TOPICS: every one the account describes in some detail, from this list only: voices (hallucinations of any
sense), persecution, reference (special meaning, signs, messages), grandiosity (incl. mania), thought (insertion,
broadcast, withdrawal, mind-reading), passivity (being controlled), religious, unreality (derealisation,
depersonalisation), catatonia, negative (negative symptoms), disorganised, substance (drug-linked), perinatal,
prodrome (early warning signs), suicidality (incl. self-harm), insight (insight returning, recovery), treatment
(medication, therapy), hospital (admission, police, involuntary care)."""

RUBRIC_V10 = """You grade first-person Reddit accounts of psychosis or mania for a psychiatry teaching archive. A
psychiatrist reads the best of them to understand what these states are like from the inside: how they begin, what
they are like, and how insight returns.

Grade four criteria, 0-3 each:
ONSET: the early, subtle, insidious changes before it was obvious (perception, meaning, sleep, mood, thinking,
behaviour), ideally in sequence.
  0 absent. 1 mentioned in passing ("it started with not sleeping"). 2 described with some sequence or detail.
  3 a vivid, step-by-step account of how it crept in.
INSIGHT: reflection with hindsight on what was happening in their mind, why it felt real or convincing, and how
insight returned (or didn't).
  0 none, or still convinced. 1 a label or a sentence of hindsight. 2 genuine reflection on the experience.
  3 rich, specific reflection on how the beliefs took hold and how they let go.
PHENOMENOLOGY: concrete, specific detail of the experience from the inside: what was seen, heard, believed and
felt; the texture, not just the diagnosis.
  0 none. 1 generic ("I had voices and paranoia"). 2 some concrete detail. 3 detailed and particular: the kind of
  detail a clinician remembers.
ARTICULACY: clear, vivid, memorable writing; a reader can follow it and it stays with them.
  0 hard to follow. 1 plain but readable. 2 clear and engaging. 3 striking and memorable.

SCORE, 1-10: how exceptional this is as a window into lived experience, for the archive.
  9-10 exceptional: you would hand it to a trainee. Strong on at least three criteria. Rare: about one good
       account in twenty.
  7-8  strong: clearly worth keeping; real detail and some hindsight.
  5-6  solid but ordinary: a genuine account with one or two strengths.
  3-4  thin: brief, generic, mostly a question, or an episode told without detail.
  1-2  not the writer's own account of their own psychosis or mania (a carer, a question, general discussion, news,
       a meme), or incoherent.
Judge the telling, not the illness: a mild episode told vividly and with insight outranks a dramatic one told in two
lines. Length helps only when it adds detail. An episode still under way can score well on onset and phenomenology
but has no hindsight, so it rarely goes above 7.

STANCE: "retrospective" (looking back on an episode that has passed), "current" (happening to them now, e.g. an
onset under way), "mixed", or "other" (not the writer's own experience).
""" + TOPIC_LIST

RUBRIC_V11 = """You grade first-person Reddit accounts of psychosis or mania for a psychiatry teaching archive.
What the archive most needs, and rarely gets, is the inside of SEVERE episodes: frank psychosis or psychotic mania
(fixed delusions acted on, hallucinations, thought disorder, catatonia; often ending in hospital, police or
involuntary care), recalled in detail afterwards. Insight into a severe state is worth far more than insight into a
mild one: the more psychotic the writer was, the more valuable a detailed account becomes. Many people remember little
of their worst days. An account pieced together from what family, friends, staff or medical records told them about
what they said, did and believed counts as fully as direct memory.

Grade five criteria, 0-3 each:
SEVERITY: how severe the state described was.
  0 no psychosis or mania (anxiety, low mood, intrusive thoughts, depersonalisation on its own, a question).
  1 mild or brief: fleeting paranoia, hypnagogic or intoxication experiences, hypomania.
  2 a clear psychotic or manic episode: firm delusions or hallucinations that changed what they did.
  3 severe: delusions acted on, out of touch with reality for days or longer, disorganisation or catatonia, danger to
    self or others, hospital, police or involuntary care.
PHENOMENOLOGY: how much of the acute phase itself is recovered, at its height: what they believed, perceived, said and
did, from memory or from what others told them.
  0 none. 1 a summary. 2 some specific scenes. 3 rich, particular detail of the worst of it.
ONSET: the early, subtle changes before it was obvious (perception, meaning, sleep, mood, thinking, behaviour).
  0 absent. 1 in passing. 2 some sequence or detail. 3 a vivid, step-by-step account of how it crept in.
INSIGHT: hindsight on what was happening in their mind, why it felt real, and how insight returned (or didn't).
  0 none, or still convinced. 1 a label or a sentence. 2 genuine reflection. 3 rich, specific reflection.
ARTICULACY: clear, vivid, memorable writing. 0 hard to follow. 1 plain. 2 clear and engaging. 3 striking.

SCORE, 1-10: how valuable this is to the archive.
  9-10 a severe episode (severity 3) recalled in rich detail, from memory or from what others told them, with real
       hindsight. You would hand it to a trainee. Rare.
  7-8  a severe episode told with good detail, or a clear episode (severity 2) told exceptionally well.
  5-6  a genuine episode with one or two strengths, or a severe one told thinly.
  3-4  thin, brief or mostly a question; or a mild experience, however well written.
  1-2  not the writer's own experience of psychosis or mania, or incoherent.
Hard limits: severity 0 or 1 scores at most 5, however vivid or insightful. An episode still under way, with no
hindsight yet, rarely goes above 6. Judge the account, not the writing alone: a severe episode told plainly but in
detail outranks a mild one told beautifully.

STANCE: "retrospective" (looking back on an episode that has passed), "current" (happening to them now), "mixed", or
"other" (not the writer's own experience).
""" + TOPIC_LIST

FMT_DIRECT = ('Reply with JSON only, no other text:\n{"score": n, "onset": n, "insight": n, "phenomenology": n, '
              '"articulacy": n, "stance": "...", "topics": ["..."], "note": "under 15 words on what lifts or sinks it"}')
FMT_REASON = ('Reply with JSON only, no other text. Fill "evidence" first (under 15 words each, from the account), '
              'then grade from it:\n{"evidence": {"onset": "...", "insight": "...", "phenomenology": "...", '
              '"articulacy": "..."}, "score": n, "onset": n, "insight": n, "phenomenology": n, "articulacy": n, '
              '"stance": "...", "topics": ["..."], "note": "under 15 words on what lifts or sinks it"}')

# prompt variants tried by tune(); cheapest first, so ties go to the cheaper one
FMT_V11_DIRECT = ('Reply with JSON only, no other text:\n{"score": n, "severity": n, "phenomenology": n, "onset": n, '
                  '"insight": n, "articulacy": n, "stance": "...", "topics": ["..."], '
                  '"note": "under 15 words on what lifts or sinks it"}')
FMT_V11_REASON = ('Reply with JSON only, no other text. Fill "evidence" first (under 15 words each, from the account), '
                  'then grade from it:\n{"evidence": {"severity": "...", "phenomenology": "...", "onset": "...", '
                  '"insight": "..."}, "score": n, "severity": n, "phenomenology": n, "onset": n, "insight": n, '
                  '"articulacy": n, "stance": "...", "topics": ["..."], "note": "under 15 words on what lifts or sinks it"}')
CURRENT_RUBRIC = "v11"     # a config tuned on another rubric is re-tuned (and everything re-graded) on the next run

VARIANTS = {
    # think: None = thinking switched off (fast, cheap); "low" = Haiku thinks briefly before answering
    "v9": {"rubric": "v9", "anchors": 0, "reason": False, "samples": 1, "think": None},
    "v10": {"rubric": "v10", "anchors": 0, "reason": False, "samples": 1, "think": None},
    "v10_reason": {"rubric": "v10", "anchors": 0, "reason": True, "samples": 1, "think": None},
    "v10_think": {"rubric": "v10", "anchors": 0, "reason": False, "samples": 1, "think": "low"},
    "v10_ex4": {"rubric": "v10", "anchors": 4, "reason": False, "samples": 1, "think": None},
    "v10_ex8": {"rubric": "v10", "anchors": 8, "reason": False, "samples": 1, "think": None},
    "v10_reason_ex8": {"rubric": "v10", "anchors": 8, "reason": True, "samples": 1, "think": None},
    "v10_think_ex8": {"rubric": "v10", "anchors": 8, "reason": False, "samples": 1, "think": "low"},
    "v10_reason_ex8_x3": {"rubric": "v10", "anchors": 8, "reason": True, "samples": 3, "think": None},
    # v11 (7 Dec 2026): severe episodes and recalled or relayed acute phases first. No worked examples: the 25 blind
    # grades were made against the older brief, and leaving them out keeps a full re-grade inside the budget.
    "v11": {"rubric": "v11", "anchors": 0, "reason": False, "samples": 1, "think": None},
    "v11_reason": {"rubric": "v11", "anchors": 0, "reason": True, "samples": 1, "think": None},
    "v11_think": {"rubric": "v11", "anchors": 0, "reason": False, "samples": 1, "think": "low"},
}
MIN_SUCCESS = 0.8          # a prompt whose replies can't be read this often is out, however well the rest agree
DEFAULT_VARIANT = "v11_reason"


def api_key() -> str | None:
    """ANTHROPIC_API_KEY from Colab's secrets (the key icon on the left), or the environment."""
    try:
        from google.colab import userdata  # type: ignore
        k = userdata.get("ANTHROPIC_API_KEY")
        if k:
            return k.strip()
    except Exception:  # noqa: BLE001 — not in Colab, no secret saved, or access not granted
        pass
    import os
    return (os.environ.get("ANTHROPIC_API_KEY") or "").strip() or None


def make_client(key: str):
    import anthropic  # pip install anthropic
    return anthropic.Anthropic(api_key=key, max_retries=8)


def itemkey(secret: str, kind: str, id_: str) -> str:
    """The export's pseudonymous item key (same as export.py's itemkey macro)."""
    return "i_" + hashlib.sha256((secret.replace("'", "") + kind + id_).encode()).hexdigest()[:12]


def spearman(a, b) -> float | None:
    """Rank correlation with tied ranks averaged (grades are mostly whole numbers, so ties matter)."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or a.std() == 0 or b.std() == 0:
        return None

    def ranks(x):
        order = x.argsort()
        r = np.empty(len(x))
        r[order] = np.arange(len(x), dtype=float)
        for v in np.unique(x):
            m = x == v
            r[m] = r[m].mean()
        return r
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def _text_of(msg) -> str:
    out = []
    for b in getattr(msg, "content", None) or []:
        t = getattr(b, "text", None)
        if t is None and isinstance(b, dict):
            t = b.get("text")
        if t:
            out.append(t)
    return "".join(out)


def _usage(u) -> dict:
    g = (lambda k: getattr(u, k, None)) if not isinstance(u, dict) else u.get
    return {"in": g("input_tokens") or 0, "out": g("output_tokens") or 0,
            "cache_write": g("cache_creation_input_tokens") or 0, "cache_read": g("cache_read_input_tokens") or 0}


class Grader:
    def __init__(self, client, model: str = MODEL, variant: str = DEFAULT_VARIANT, anchors: list | None = None,
                 calibration: tuple | list | None = None, budget_usd: float = 5.0, spent_usd: float = 0.0,
                 temperature_ok: bool = True, thinking_ok: bool = True, effort_ok: bool = True, log=print,
                 on_spend=None):
        self.client, self.model, self.log = client, model, log
        self.variant = variant if variant in VARIANTS else DEFAULT_VARIANT
        self.v = VARIANTS[self.variant]
        self.anchors = list(anchors or [])[: self.v["anchors"]]
        if self.v["anchors"] and len(self.anchors) < self.v["anchors"]:
            self.log(f"  grader: {self.variant} wants {self.v['anchors']} worked examples, has {len(self.anchors)}")
        self.calibration = tuple(calibration) if calibration else (0.0, 1.0)
        self.budget, self.spent, self.committed = float(budget_usd), float(spent_usd), 0.0
        self.temperature_ok, self.thinking_ok, self.effort_ok = temperature_ok, thinking_ok, effort_ok
        self.on_spend = on_spend
        self.calls = self.failures = self.truncated = 0
        self.last_bad = ""                  # the last unreadable reply, for the run log
        self._lock = threading.Lock()
        self._system = self._build_system()

    # ---------------------------------------------------------------- prompt
    @property
    def label(self) -> str:
        return f"{self.model} ({self.variant})"

    def _build_system(self) -> str:
        if self.v["rubric"] == "v9":
            rubric = RUBRIC_V9.split("Reply with JSON only")[0].rstrip()
        elif self.v["rubric"] == "v11":
            rubric = RUBRIC_V11.rstrip()
        else:
            rubric = RUBRIC_V10.rstrip()
        parts = [rubric]
        if self.anchors:
            parts.append("WORKED EXAMPLES, graded by the archive's psychiatrist. Match his standards: the same post "
                         "should get the same grades from you.")
            for i, a in enumerate(self.anchors, 1):
                txt = (a.get("text") or "")
                cut = len(txt) > ANCHOR_CHARS
                g = (f"score {a.get('score')}/10; onset {a.get('onset', '?')}, insight {a.get('insight', '?')}, "
                     f"phenomenology {a.get('phenomenology', '?')}, articulacy {a.get('articulacy', '?')}"
                     + (f"; stance {a['stance']}" if a.get("stance") else "")
                     + (f'; his note: "{a["note"]}"' if a.get("note") else ""))
                parts.append(f"--- Example {i} (his grades: {g})\n{txt[:ANCHOR_CHARS]}{' [...cut]' if cut else ''}")
            parts.append("--- end of examples")
        if self.v["rubric"] == "v11":
            fmt = FMT_V11_REASON if self.v["reason"] else FMT_V11_DIRECT
        else:
            fmt = FMT_REASON if self.v["reason"] else FMT_DIRECT
        parts.append("The account to grade is in the next message. " + fmt)
        return "\n\n".join(parts)

    def params(self, text: str, sample: int = 0, max_tokens: int | None = None) -> dict:
        """The request body. Haiku 5.5 thinks before answering unless told not to, and thinking counts against
        max_tokens: v10.0 left it on with a 350-token cap, so most replies were cut off before the JSON."""
        think = self.v.get("think")
        p = {"model": self.model,
             "system": [{"type": "text", "text": self._system, "cache_control": {"type": "ephemeral"}}],
             "messages": [{"role": "user", "content": "ACCOUNT:\n" + (text or "")[:MAX_CHARS]}]}
        if think or not self.thinking_ok:
            # thinking wanted, or this model won't switch it off: give it room and keep it brief
            if think and self.thinking_ok:
                p["thinking"] = {"type": "adaptive"}
            if self.effort_ok:
                p["output_config"] = {"effort": think or "low"}
            p["max_tokens"] = max_tokens or 6000
        else:
            p["thinking"] = {"type": "disabled"}
            p["max_tokens"] = max_tokens or (1000 if self.v["reason"] else 500)
            if self.temperature_ok:
                p["temperature"] = 0.0 if self.v["samples"] == 1 else 0.7
        return p

    # ---------------------------------------------------------------- money
    def cost(self, usage, batch: bool = False) -> float:
        pr = PRICES.get(self.model, PRICES[MODEL])
        u = _usage(usage)
        c = (u["in"] * pr["in"] + u["out"] * pr["out"] + u["cache_write"] * pr["cache_write"]
             + u["cache_read"] * pr["cache_read"]) / 1e6
        return c * (0.5 if batch else 1.0)

    def estimate(self, text: str, batch: bool = True) -> float:
        """Rough cost of grading one post (no cache discount assumed)."""
        pr = PRICES.get(self.model, PRICES[MODEL])
        tin = (len(self._system) + min(len(text or ""), MAX_CHARS)) / 3.6 + 30
        tout = (260 if self.v["reason"] else 130) + (500 if (self.v.get("think") or not self.thinking_ok) else 0)
        return self.v["samples"] * (tin * pr["in"] + tout * pr["out"]) / 1e6 * (0.5 if batch else 1.0)

    def charge(self, usd: float) -> None:
        with self._lock:
            self.spent += usd
        if self.on_spend:
            try:
                self.on_spend(self.spent)
            except Exception:  # noqa: BLE001
                pass

    def left(self) -> float:
        return self.budget - self.spent - self.committed

    def can_spend(self) -> bool:
        return self.left() > 0.002

    # ---------------------------------------------------------------- grading
    def _send(self, p: dict):
        """messages.create, with the newer request fields sent as extra_body so older SDKs pass them through."""
        core = {k: v for k, v in p.items() if k in ("model", "max_tokens", "system", "messages", "temperature")}
        extra = {k: v for k, v in p.items() if k not in core}
        return self.client.messages.create(**core, **({"extra_body": extra} if extra else {}))

    def _call(self, text: str, sample: int = 0, max_tokens: int | None = None):
        """One request; if the model refuses a setting (temperature, switching thinking off, effort), drop that
        setting for good and try again."""
        for _ in range(4):
            try:
                return self._send(self.params(text, sample, max_tokens))
            except Exception as e:  # noqa: BLE001
                m = str(e).lower()
                if "temperature" in m and self.temperature_ok:
                    self.temperature_ok = False
                elif "thinking" in m and self.thinking_ok:
                    self.thinking_ok = False
                elif ("output_config" in m or "effort" in m) and self.effort_ok:
                    self.effort_ok = False
                else:
                    raise
                self.log(f"  grader: {self.model} refused a setting ({str(e)[:120]}); retrying without it")
        return self._send(self.params(text, sample, max_tokens))

    def _one(self, text: str, sample: int = 0) -> dict | None:
        msg = self._call(text, sample)
        self.charge(self.cost(getattr(msg, "usage", None) or {}))
        d = parse_judgment(_text_of(msg))
        if d is None and getattr(msg, "stop_reason", "") == "max_tokens":
            with self._lock:
                self.truncated += 1
            msg = self._call(text, sample, max_tokens=8000)          # cut off: once more with plenty of room
            self.charge(self.cost(getattr(msg, "usage", None) or {}))
            d = parse_judgment(_text_of(msg))
        if d is None:
            self.last_bad = f"stop_reason={getattr(msg, 'stop_reason', '?')}: {_text_of(msg)[:240]!r}"
        return d

    def combine(self, outs: list) -> dict | None:
        outs = [o for o in outs if o]
        if not outs:
            return None
        d = dict(outs[0])
        for k in ("score", "onset", "insight", "phenomenology", "articulacy"):
            d[k] = round(sum(o[k] for o in outs) / len(outs), 2)
        sv = [o.get("severity") for o in outs if o.get("severity") is not None]
        d["severity"] = round(sum(sv) / len(sv), 2) if sv else None
        d["raw_score"] = d["score"]
        a, b = self.calibration
        d["score"] = round(min(10.0, max(1.0, a + b * d["raw_score"])), 2)
        d["model"] = self.label
        return d

    def rate(self, text: str) -> dict | None:
        if not self.can_spend():
            return None
        outs = []
        for j in range(self.v["samples"]):
            with self._lock:
                self.calls += 1
            outs.append(self._one(text, j))
        d = self.combine(outs)
        if d is None:
            with self._lock:
                self.failures += 1
        return d

    def raw(self, text: str) -> dict | None:
        """Grade without calibration (for tuning)."""
        cal, self.calibration = self.calibration, (0.0, 1.0)
        try:
            return self.rate(text)
        finally:
            self.calibration = cal

    def config(self) -> dict:
        return {"model": self.model, "variant": self.variant, "anchors": self.anchors,
                "calibration": list(self.calibration), "temperature_ok": self.temperature_ok,
                "thinking_ok": self.thinking_ok, "effort_ok": self.effort_ok}


class ClaudeJudge(Judge):
    """Judge-compatible wrapper so the v8 engine and JudgePool can use a Grader (one stage, no confirm)."""

    def __init__(self, grader: Grader, log=print):
        super().__init__(generate=lambda p: "", model=grader.label, log=log, pause_seconds=300.0)
        self.grader = grader
        self.confirm_generate = None

    def available(self) -> bool:
        return super().available() and self.grader.can_spend()

    def describe(self) -> str:
        return f"{self.grader.label}, US${self.grader.spent:.2f} of US${self.grader.budget:.2f} spent"

    def rate(self, text: str, stage: str = "screen") -> dict | None:
        if not self.available():
            return None
        for attempt in range(2):
            try:
                with self._lock:
                    self.calls += 1
                d = self.grader.rate(text)
                if d:
                    with self._lock:
                        self.failures = 0
                        self.successes += 1
                    return d
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if any(s in msg.lower() for s in ("credit balance", "billing", "authentication", "invalid x-api-key",
                                                  "permission")):
                    self.enabled = False
                    self.log(f"  Claude grader stopped: {msg[:160]}")
                    return None
                self.log(f"  Claude grader call failed ({msg[:120]})")
                time.sleep(self.retry_sleep * (attempt + 1))
        self._failed()
        return None


# ==================================================================== gold, silver and tuning
def load_gold(grading_set: dict, grades: dict) -> list[dict]:
    """Join Brendan's grades (from the reader's grading view) to the set's texts."""
    g = grades.get("grades", grades.get("cases", grades)) if isinstance(grades, dict) else {}
    out = []
    for c in grading_set.get("cases", []):
        x = g.get(c["k"]) or {}
        if x.get("score") is None:
            continue
        out.append({"k": c["k"], "text": c.get("x", ""), "score": float(x["score"]),
                    **{f: x.get(f) for f in ("onset", "insight", "phenomenology", "articulacy", "stance", "note")}})
    return out


def silver_sample(store: Store, n: int = 150, exclude_keys: set | None = None, secret: str = "", seed: int = 10) -> list:
    """Old (Gemini) judgments with their texts, spread across the score range."""
    # the older (Gemini) grade: still in score where it hasn't been re-graded, kept in prev_score where it has
    rows = store.con.execute("""
        SELECT j.kind, j.id,
               CASE WHEN coalesce(j.model, '') LIKE 'claude%' THEN j.prev_score ELSE j.score END AS s,
               coalesce(i.title || chr(10) || chr(10), '') || coalesce(i.body, '') AS text
        FROM judgments j JOIN items i ON i.kind = j.kind AND i.id = j.id
        WHERE (coalesce(j.model, '') NOT LIKE 'claude%' AND j.score IS NOT NULL)
           OR (coalesce(j.model, '') LIKE 'claude%' AND j.prev_score IS NOT NULL
               AND coalesce(j.prev_model, '') NOT LIKE 'claude%')""").fetchall()
    ex = exclude_keys or set()
    rows = [r for r in rows if not (secret and itemkey(secret, r[0], r[1]) in ex) and len(r[3] or "") > 200]
    rng = random.Random(seed)
    bins = [(1, 3), (3, 5), (5, 7), (7, 8), (8, 9), (9, 11)]
    per = max(1, n // len(bins))
    out = []
    for lo, hi in bins:
        b = [r for r in rows if lo <= float(r[2]) < hi]
        rng.shuffle(b)
        out += b[:per]
    from .export import scrub_py
    return [{"kind": k, "id": i, "score": float(s), "text": scrub_py(t)} for k, i, s, t in out]


def select_anchors(gold: list, k: int = 8) -> list:
    """k of his graded posts spread across his score range, preferring ones he wrote a note on."""
    if len(gold) < k + 6:
        return []
    g = sorted(gold, key=lambda x: (x["score"], -len(x.get("note") or "")))
    picks, used = [], set()
    for j in range(k):
        target = round(j * (len(g) - 1) / max(1, k - 1))
        best = min((i for i in range(len(g)) if i not in used),
                   key=lambda i: (abs(i - target), 0 if g[i].get("note") else 1))
        used.add(best)
        picks.append(g[best])
    # alternate high and low so example order doesn't teach a drift
    picks.sort(key=lambda x: x["score"])
    order = [picks[i] for pair in zip(range(len(picks) // 2), range(len(picks) - 1, len(picks) // 2 - 1, -1))
             for i in pair]
    if len(picks) % 2:
        order.append(picks[len(picks) // 2])
    return order


def fit_calibration(raw: list, target: list, min_rho: float = 0.4) -> tuple[float, float]:
    """Line the grader's scale up with his, without squashing it.

    v10.1 fitted a least-squares line (raw -> his score). With weak agreement that line regresses to his mean:
    on gs1 it came out as 2.89 + 0.60 x raw, so a perfect 10 became 8.9 and no post could ever reach a diamond.
    Now: linear equating (match the mean and spread), only when the grader and he agree reasonably (rank
    agreement >= min_rho on >= 15 posts); otherwise the grader's own scale stands. A raw 10 always reaches 9.5+."""
    import numpy as np
    x, y = np.asarray(raw, float), np.asarray(target, float)
    if len(x) < 15 or x.std() == 0 or y.std() == 0:
        return 0.0, 1.0
    rho = spearman(x, y)
    if rho is None or rho < min_rho:
        return 0.0, 1.0
    b = float(np.clip(y.std() / x.std(), 0.7, 1.5))
    a = float(y.mean() - b * x.mean())
    if a + 10 * b < 9.5:
        a = 9.5 - 10 * b
    return round(a, 3), round(b, 3)


def sane_calibration(cal) -> tuple[float, float]:
    """A stored calibration that can't reach a diamond (or runs backwards) is replaced by the grader's own scale."""
    try:
        a, b = float(cal[0]), float(cal[1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 1.0
    if b <= 0 or a + 10 * b < 9.5 or a + 1 * b > 4:
        return 0.0, 1.0
    return a, b


def tune(client, gold: list, silver: list, model: str = MODEL, variants: list | None = None, workers: int = 4,
         log=print, budget_usd: float = 2.0) -> dict:
    """Try prompt variants; keep the one that agrees best with Brendan (and, as a tie-break, with the old grades).

    Worked examples come from his grades, so variants are compared on the posts he graded that are NOT examples.
    Returns the chosen config (with calibration onto his scale) and a report of every variant."""
    wanted = [v for v in (variants or list(VARIANTS)) if v in VARIANTS]
    # worked examples are only set aside when some variant uses them; otherwise every one of his grades is a test
    anchors = select_anchors(gold, 8) if any(VARIANTS[v]["anchors"] for v in wanted) else []
    ak = {a["k"] for a in anchors}
    held = [g for g in gold if g["k"] not in ak]
    names = [v for v in wanted if VARIANTS[v]["anchors"] == 0 or anchors]
    log(f"  tuning {len(names)} prompt variants on {len(held)} of your grades (+{len(anchors)} used as worked "
        f"examples) and {len(silver)} older grades")
    spent = [0.0]
    bad: list = []
    lock = threading.Lock()

    def run(name: str) -> dict:
        gr = Grader(client, model=model, variant=name, anchors=anchors, budget_usd=budget_usd, log=log)
        posts = [("g", p) for p in held] + [("s", p) for p in silver]

        def one(item):
            try:
                return item, gr.raw(item[1]["text"])
            except Exception as e:  # noqa: BLE001
                log(f"    {name}: call failed ({str(e)[:100]})")
                return item, None
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(one, posts))
        with lock:
            spent[0] += gr.spent
        gx = [(p["score"], r["raw_score"]) for (t, p), r in res if t == "g" and r]
        sx = [(p["score"], r["raw_score"]) for (t, p), r in res if t == "s" and r]
        rg = spearman([a for a, _ in gx], [b for _, b in gx]) if len(gx) >= 5 else None
        rs = spearman([a for a, _ in sx], [b for _, b in sx]) if len(sx) >= 5 else None
        ok = (len(gx) + len(sx)) / max(1, len(posts))
        out = {"variant": name, "rho_gold": rg, "rho_silver": rs, "n_gold": len(gx), "n_silver": len(sx),
               "failed": len(posts) - len(gx) - len(sx), "usd_per_1000": round(gr.spent / max(1, len(posts)) * 1000, 3),
               "readable": round(ok, 3), "temperature_ok": gr.temperature_ok, "thinking_ok": gr.thinking_ok,
               "effort_ok": gr.effort_ok, "_gx": gx}
        log(f"    {name}: agreement with you {_f(rg)}, with the old grades {_f(rs)}, {ok:.0%} of replies readable, "
            f"US${out['usd_per_1000']:.2f} per 1,000 posts" + (f"; last unreadable reply {gr.last_bad}"
                                                              if ok < 1 and gr.last_bad else ""))
        if ok < MIN_SUCCESS:
            bad.append(f"{name}: {gr.last_bad}")
        return out

    report = [run(n) for n in names]
    use_gold = len(held) >= 10
    usable = [r for r in report if r["readable"] >= MIN_SUCCESS]
    if not usable:
        for r in report:
            r.pop("_gx", None)
        raise RuntimeError("the grader's replies couldn't be read (" + "; ".join(bad[:2])[:300] + ")")

    def obj(r):
        # Each kind of agreement counts in proportion to how much evidence is behind it: 17 of his grades are a
        # noisy yardstick (about +-0.3), so they get about a third of the say against 120 older grades.
        if use_gold and r["rho_gold"] is not None:
            wg = r["n_gold"] / (r["n_gold"] + 30.0)
            return wg * r["rho_gold"] + (1 - wg) * (r["rho_silver"] or 0.0)
        return r["rho_silver"] if r["rho_silver"] is not None else -9.0
    best = max(usable, key=obj)
    for r in usable:            # within 0.02 of the best, the cheapest wins
        if obj(r) >= obj(best) - 0.02 and r["usd_per_1000"] < best["usd_per_1000"]:
            best = r
    gx = best.pop("_gx")
    for r in report:
        r.pop("_gx", None)
    cal = fit_calibration([b for _, b in gx], [a for a, _ in gx]) if use_gold else (0.0, 1.0)
    cfg = {"version": 1, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "model": model,
           "variant": best["variant"], "anchors": [{k: a.get(k) for k in ("k", "text", "score", "onset", "insight",
                                                                           "phenomenology", "articulacy", "stance",
                                                                           "note")} for a in anchors],
           "calibration": list(cal), "calibration_method": "equating (v10.2)",
           "gold_pairs": [[round(b, 2), a] for a, b in gx],
           "temperature_ok": best["temperature_ok"], "thinking_ok": best["thinking_ok"],
           "effort_ok": best["effort_ok"], "gold_n": len(gold),
           "chosen_by": "your grades" if use_gold else "the old grades (you hadn't graded enough yet)",
           "tuning_usd": round(spent[0], 4), "report": report}
    log(f"  chose {best['variant']} ({cfg['chosen_by']}); calibration {cal[0]:+.2f} + {cal[1]:.2f} x raw; "
        f"tuning cost US${spent[0]:.2f}")
    return cfg


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def grader_from_config(client, cfg: dict | None, budget_usd: float, spent_usd: float = 0.0, log=print,
                       on_spend=None, model: str | None = None) -> Grader:
    cfg = cfg or {}
    cal = cfg.get("calibration")
    if cal is not None and tuple(sane_calibration(cal)) != tuple(float(c) for c in cal):
        log(f"  grader: stored calibration {cal} can't reach a diamond score; using the grader's own scale instead")
        cal = (0.0, 1.0)
    return Grader(client, model=model or cfg.get("model") or MODEL, variant=cfg.get("variant") or DEFAULT_VARIANT,
                  anchors=cfg.get("anchors"), calibration=cal, budget_usd=budget_usd,
                  spent_usd=spent_usd, temperature_ok=cfg.get("temperature_ok", True),
                  thinking_ok=cfg.get("thinking_ok", True), effort_ok=cfg.get("effort_ok", True), log=log,
                  on_spend=on_spend)


def report_md(cfg: dict) -> str:
    rows = ["| variant | agreement with you | with old grades | replies readable | US$ per 1,000 posts |",
            "|---|---|---|---|---|"]
    for r in cfg.get("report", []):
        mark = " **(chosen)**" if r["variant"] == cfg.get("variant") else ""
        rows.append(f"| {r['variant']}{mark} | {_f(r['rho_gold'])} (n={r['n_gold']}) | {_f(r['rho_silver'])} "
                    f"(n={r['n_silver']}) | {r.get('readable', 0):.0%} | {r['usd_per_1000']:.2f} |")
    a, b = cfg.get("calibration") or (0, 1)
    return "\n".join([
        "# Grader tuning", "",
        f"Model {cfg.get('model')}, tuned {cfg.get('created')}. Chosen by {cfg.get('chosen_by')}: "
        f"**{cfg.get('variant')}**.", "",
        "Agreement is Spearman rank correlation with your blind grades (posts you graded that were not used as worked "
        "examples) and with the older Gemini grades. With twenty-odd posts the uncertainty on agreement with you is "
        "roughly ±0.3, so treat small differences as ties.", "",
        *rows, "",
        f"Calibration onto your scale: score = {a:+.2f} + {b:.2f} × raw score (clamped to 1–10). It is applied only "
        "when the grader agrees with you at 0.4 or better; otherwise the grader's own scale stands.",
        f"Tuning cost: US${cfg.get('tuning_usd', 0):.2f}.", ""])


# ==================================================================== the bulk job
class Backlog:
    """Grades many posts through the Message Batches API (half price, usually done within the hour).

    Batches survive the Colab session: their ids live in the run database, and the next session collects them."""
    STATE = "claude:batches"

    def __init__(self, grader: Grader, store: Store, log=print, chunk: int = 4000, poll_every: float = 90.0):
        self.g, self.store, self.log, self.chunk, self.poll_every = grader, store, log, chunk, poll_every
        self.last_poll = 0.0
        self.submitted = self.ingested = 0
        self.g.committed = sum(b.get("est", 0.0) for b in self.pending)

    @property
    def pending(self) -> list:
        try:
            return json.loads(self.store.get_state(self.STATE, "[]") or "[]")
        except json.JSONDecodeError:
            return []

    def _save(self, batches: list) -> None:
        self.store.set_state(self.STATE, json.dumps(batches))
        self.g.committed = sum(b.get("est", 0.0) for b in batches)

    @staticmethod
    def cid(kind: str, id_: str, j: int) -> str | None:
        c = f"{'p' if kind == 'post' else 'c'}-{id_}-{j}"
        return c if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", c) else None

    @staticmethod
    def parse_cid(c: str) -> tuple[str, str]:
        k, rest = c.split("-", 1)
        return ("post" if k == "p" else "comment"), rest.rsplit("-", 1)[0]

    def affordable(self, items: list, reserve: float = 0.0) -> list:
        room, out = self.g.left() - reserve, []
        for it in items:
            c = self.g.estimate(it["text"], batch=True)
            if c > room:
                break
            room -= c
            out.append(it)
        return out

    def submit(self, items: list, why: str = "") -> int:
        """items: dicts with kind, id, text. Returns how many posts went in."""
        n = 0
        for s in range(0, len(items), self.chunk):
            part = items[s: s + self.chunk]
            reqs = []
            for it in part:
                for j in range(self.g.v["samples"]):
                    c = self.cid(it["kind"], it["id"], j)
                    if c:
                        reqs.append({"custom_id": c, "params": self.g.params(it["text"], j)})
            if not reqs:
                continue
            b = self.g.client.messages.batches.create(requests=reqs)
            est = sum(self.g.estimate(it["text"], batch=True) for it in part)
            bl = self.pending
            bl.append({"id": b.id, "n": len(part), "est": round(est, 4), "why": why,
                       "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
            self._save(bl)
            n += len(part)
            self.log(f"  sent {len(part):,} posts to Claude as one batch ({why}; about US${est:.2f})")
        self.submitted += n
        return n

    def poll(self, force: bool = False) -> list:
        """Finished batches -> [(kind, id, grades or None)]. Cheap to call often: checks at most every poll_every s."""
        if not self.pending or (not force and time.monotonic() - self.last_poll < self.poll_every):
            return []
        self.last_poll = time.monotonic()
        out, keep = [], []
        for b in self.pending:
            try:
                info = self.g.client.messages.batches.retrieve(b["id"])
            except Exception as e:  # noqa: BLE001
                self.log(f"  couldn't check batch {b['id'][-8:]} ({str(e)[:80]})")
                keep.append(b)
                continue
            if getattr(info, "processing_status", "") != "ended":
                keep.append(b)
                continue
            got: dict = {}
            usd = 0.0
            try:
                for e in self.g.client.messages.batches.results(b["id"]):
                    res = e.result
                    if getattr(res, "type", "") != "succeeded":
                        got.setdefault(self.parse_cid(e.custom_id), [])
                        continue
                    usd += self.g.cost(res.message.usage, batch=True)
                    got.setdefault(self.parse_cid(e.custom_id), []).append(parse_judgment(_text_of(res.message)))
            except Exception as e:  # noqa: BLE001
                self.log(f"  couldn't read batch {b['id'][-8:]} results ({str(e)[:80]}); will retry")
                keep.append(b)
                continue
            self.g.charge(usd)
            for (kind, id_), outs in got.items():
                out.append((kind, id_, self.g.combine(outs)))
            ok = sum(1 for o in out[-len(got):] if o[2]) if got else 0
            self.log(f"  batch {b['id'][-8:]} done: {ok:,} of {b['n']:,} posts graded, US${usd:.2f}")
        self._save(keep)
        self.ingested += sum(1 for o in out if o[2])
        return out

    # ---- engine glue -------------------------------------------------
    def kickoff(self, eng, regrade_old: bool = True, limit: int = 25000, reserve_share: float = 0.15) -> None:
        """At the start of a session: collect any finished batches, then (if none are pending) send the backlog:
        everything graded by another model or prompt, then the best unjudged candidates by the learner's prediction."""
        self.poll_into(eng, force=True)
        if self.pending:
            self.log(f"  {len(self.pending)} Claude batch(es) from earlier still processing; collecting as they finish")
            return
        items = []
        if regrade_old:
            from .export import scrub_py
            rows = self.store.con.execute("""
                SELECT j.kind, j.id, coalesce(i.title || chr(10) || chr(10), '') || coalesce(i.body, '')
                FROM judgments j JOIN items i ON i.kind = j.kind AND i.id = j.id
                WHERE coalesce(j.model, '') <> ? ORDER BY j.score DESC""", [self.g.label]).fetchall()
            old = [{"kind": k, "id": i, "text": scrub_py(t), "old": True} for k, i, t in rows if t]
            share = float(getattr(eng, "grade_share", 1.0))
            if share < 1.0:                 # v12 hybrid: re-grade only the best-scored share of the older grades
                old = old[:max(1, int(round(share * len(old))))]
            items += old
        floor = float(getattr(eng, "judge_floor", 0.0)) if getattr(eng, "grade_share", 1.0) < 1.0 else -1e9
        cands = sorted((c for key, c in eng.cands.items() if key not in eng.inflight and c.get("text")
                        and c.get("pred", 0.0) >= floor), key=lambda c: -c.get("pred", 0.0))
        from .export import scrub_py
        items += [{"kind": c["kind"], "id": c["id"], "text": scrub_py(c["text"])} for c in cands]
        items = items[:limit]
        reserve = max(0.5, reserve_share * self.g.left())
        go = self.affordable(items, reserve=reserve)
        if not go:
            self.log(f"  Claude grader: nothing to send in bulk (US${self.g.left():.2f} of budget left)")
            return
        try:            # one ordinary call first: catches a bad key, no credits, or settings this model refuses
            if self.g.rate(go[0]["text"]) is None:
                self.log("  Claude grader test call gave nothing usable; not sending the bulk job this session")
                return
        except Exception as e:  # noqa: BLE001
            self.log(f"  Claude grader test call failed ({str(e)[:160]}); not sending the bulk job this session")
            return
        n_old = sum(1 for x in go if x.get("old"))
        for x in go:
            if not x.get("old"):
                eng.inflight.add((x["kind"], x["id"]))     # the live judge leaves these to the batch
        self.submit(go, why=f"{n_old:,} re-grades of older grades, {len(go) - n_old:,} new candidates")
        if len(go) < len(items):
            self.log(f"  budget covers {len(go):,} of {len(items):,} waiting posts; raise MAX_SPEND_USD to grade more")

    def poll_into(self, eng, force: bool = False) -> int:
        from .judge import store_judgment
        n = 0
        for kind, id_, r in self.poll(force=force):
            key = (kind, id_)
            c = eng.cands.get(key)
            if c is not None:
                eng._record(c, "screen", r)
            else:
                eng.inflight.discard(key)
                if r:
                    store_judgment(self.store, {"kind": kind, "id": id_}, r, "regrade")
                    eng.judged[key] = r["score"]
                    eng.judged_session += 1
                    eng.since_fit += 1
            n += 1 if r else 0
        return n
