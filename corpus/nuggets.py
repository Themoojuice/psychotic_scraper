"""Find the "nuggets": retrospective, insightful first-person accounts of psychosis or mania,
written with hindsight. Also flag "gold dust": accounts written from inside an active episode.

Two parts:
  score_text()  ranks any post or comment by the language of hindsight, recovery and lived
                detail, with length and votes (as a percentile within subreddit and year) as
                minor weights.
  Harvester     goes looking for them. It finds threads that ask people to describe their
                psychosis or mania (from sampled post titles, plus keyword search when the
                archive allows it) and pulls those threads' full comment trees.
"""
from __future__ import annotations

import math
import re
import time

from .config import Config
from .sources import POST_FIELDS, ArcticShiftAPI, normalise
from .store import Store

def _rx(pats):
    return [re.compile(p, re.I) for p in pats]

# ---------------------------------------------------------------- hindsight & insight
HINDSIGHT = _rx([
    r"\blooking back\b", r"\bin hindsight\b", r"\bin retrospect\b", r"\bwith hindsight\b",
    r"\bat the time,? i (?:thought|believed|was (?:sure|convinced|certain)|knew|felt)",
    r"\bi (?:now )?(?:realise|realize|understand|know|see) (?:now )?(?:that )?(?:it|they|this|none of (?:it|this)) (?:was|wasn't|were|weren't)",
    r"\b(?:it|they|none of it|none of this|the voices?) (?:wasn't|weren't|was not|were not|isn't) real\b",
    r"\bit (?:felt|seemed) (?:so |completely |totally |incredibly |100% )?real\b",
    r"\bwhen i was (?:psychotic|manic|hypomanic|unwell|sick|in (?:a |my )?(?:psychosis|episode|mania))",
    r"\bduring (?:my|the) (?:first |worst )?(?:psychosis|psychotic episode|episode|mania|manic episode|break)",
    r"\bbefore (?:i (?:got|was) (?:treatment|treated|medicated|diagnosed|help)|(?:meds|medication|treatment))",
    r"\bmy (?:delusions?|paranoia|hallucinations?|voices) (?:was|were|told|said|made|felt|started)",
    r"\bi (?:genuinely|truly|honestly|really|fully|completely) believed\b", r"\bi was (?:absolutely |completely |100% )?convinced (?:that )?",
    r"\bwhat it (?:felt|feels|was) like\b", r"\bthe best way (?:i can|to) (?:describe|explain)\b",
    r"\b(?:hard|difficult|impossible) to (?:describe|explain|put into words)\b", r"\bfrom the inside\b",
    r"\bi (?:didn't|did not|couldn't|could not) (?:realise|realize|see|tell|know) (?:that )?(?:i was|it was|anything was)",
    r"\b(?:came|coming|come) out of (?:it|the psychosis|psychosis|the episode|mania)\b",
    r"\b(?:insight|lack of insight|no insight)\b", r"\bit (?:all )?made (?:perfect )?sense (?:at the time|to me then)\b",
])
# plainer retrospective narration: weaker than HINDSIGHT on its own, strong in combination
NARRATIVE = _rx([
    r"\bmy (?:first|second|third|last|worst|latest|most recent|only)? ?(?:real |full[- ]blown |big )?(?:psychotic |manic )?(?:episode|psychosis|break|mania)\b",
    r"\bi (?:had|went through|experienced|developed|suffered) (?:a |an |my |another )?(?:\w+ )?(?:psychotic episode|psychotic break|psychosis|manic episode|manic psychosis|mania|episode)\b",
    r"\bi thought (?:that )?(?:i was|i had|i could|satan|god|the |people|everyone|my |they|someone|it was)",
    r"\bi (?:believed|was sure|was certain) (?:that )?", r"\bi would (?:feel|think|hear|see|believe|spend|stay)\b",
    r"\bi was (?:psychotically |severely |extremely |very |completely )?(?:manic|psychotic|paranoid|delusional|hallucinating)\b",
    r"\bin a (?:paranoid|manic|psychotic|delusional|hypomanic) (?:state|episode|haze|daze)\b",
    r"\bback then\b", r"\bthe first time i\b", r"\bi used to (?:think|believe|hear|see)\b",
    r"\bi (?:vividly |still |barely |don't |do not )?(?:remember|recall)\b",
    r"\bi was (?:admitted|hospitali[sz]ed|sectioned|committed|taken to)\b",
    r"\b(?:describe|explain) (?:my|the) (?:mania|psychosis|delusions?|episode|voices|experience)\b",
    r"\bmy (?:wildest|strangest|craziest|weirdest) (?:stories|delusions?|beliefs?|experiences?)\b",
    r"\bi (?:later|eventually|finally) (?:realised|realized|learned|understood|figured)\b",
    r"\b(?:a few|a couple(?: of)?|several|many|\d+|two|three|four|five|ten) (?:years|months) ago\b",
])
# the subtle, insidious onset: early changes in perception, meaning, sleep, mood (the prodrome)
ONSET = _rx([
    r"\b(?:the )?(?:very )?(?:first|earliest|early) (?:signs?|symptoms?|changes?|thing i noticed|hints?|warning)",
    r"\bit (?:all )?(?:started|began|crept|came on|snuck up|built up) (?:slowly|gradually|subtly|small|quietly|with|so)",
    r"\b(?:slowly|gradually|subtly|insidiously|bit by bit|little by little|over (?:the course of )?(?:weeks|months))\b",
    r"\b(?:in|during|over) the (?:weeks|months|days|year) (?:before|leading up|prior)",
    r"\bi (?:started|began) (?:to )?(?:notice|noticing|feel|feeling|believe|believing|hear|hearing|see|seeing|sleep less|lose)",
    r"\b(?:something|everything|things|the world|reality|people|colou?rs|music|songs) (?:felt|seemed|looked|sounded|became) "
    r"(?:off|different|strange|wrong|unreal|fake|significant|meaningful|heightened|sharper|brighter|louder|charged|staged)",
    r"\b(?:felt|feel) like (?:everything|it all|the world) (?:meant something|was connected|was a sign|was about me|had a hidden)",
    r"\b(?:dereali[sz]|depersonali[sz])\w*", r"\bprodrom\w*", r"\bdelusional mood\b", r"\b(?:ideas|thoughts) of reference\b",
    r"\bheightened (?:awareness|sense|meaning|significance|senses)\b", r"\bat first (?:it was|i thought|i didn't|it felt)",
    r"\bi didn't (?:notice|realise|realize|see) (?:it |what was happening )?at first\b",
    r"\bbefore (?:it|things|the psychosis|the mania) (?:got|became|turned) (?:bad|worse|full[- ]blown|serious)",
    r"\b(?:stopped|wasn't|barely) sleeping\b", r"\b(?:withdrew|withdrawing|isolat(?:ed|ing) myself|pulled away from)\b",
    r"\bcoincidences? (?:started|kept|began)\b", r"\bmy thoughts (?:started|began|got|became) (?:racing|faster|louder|strange)",
])
# reflective insight: meta-level understanding of what was happening in their mind
INSIGHT = _rx([
    r"\bwhat i(?:'ve| have)? learned\b", r"\bwhat (?:people|most people|others|doctors|my family) (?:don't|didn't|never) (?:understand|get|realise|realize)",
    r"\bthe (?:hardest|strangest|scariest|weirdest|most confusing) (?:part|thing) (?:to explain|to describe|was|is|about)",
    r"\bthe (?:closest|best|only) (?:analogy|comparison|way (?:i can|to) (?:describe|explain))", r"\bit(?:'s| was| is| felt) (?:like|as if|as though)\b",
    r"\bimagine (?:if|that|waking|being)\b",
    r"\bmy (?:brain|mind) (?:was|kept|had been|started) (?:assigning|connecting|making|finding|filling|creating|searching|inventing|lying|tricking)",
    r"\b(?:meaning|significance|salience)\b", r"\bpatterns? (?:everywhere|in everything)\b",
    r"\b(?:insight|self[- ]awareness|clarity) (?:came back|returned|slowly|gradually)", r"\bi (?:slowly|gradually|eventually) (?:realised|realized|came to (?:understand|accept|see)|accepted)",
    r"\bfrom the (?:outside|inside)\b", r"\bmade (?:perfect|total|complete) sense\b", r"\bthe line between\b",
    r"\b(?:reality|my reality) (?:felt|itself|became|was)\b", r"\bi (?:still )?(?:wonder|struggle with|think about) (?:whether|if|how|why)\b",
    r"\bif i(?:'m| am) (?:being )?honest\b", r"\bin a strange way\b", r"\bpart of me (?:knew|wanted|believed)\b",
])
RECOVERY = _rx([
    r"\b(?:stable|well|symptom[- ]free|psychosis[- ]free|episode[- ]free) (?:for|now|since)\b",
    r"\bremission\b", r"\b(?:fully |mostly )?recovered\b", r"\brecovery\b", r"\bmessage of hope\b",
    r"\b\d+ (?:years?|months?) after (?:an? |my |the )?(?:episode|psychosis|break|hospitali[sz]ation)\b",
    r"\b\d+ (?:years?|months?) (?:later|on|since|stable|clean|well|out)\b",
    r"\bhaven't had (?:an?|another) (?:episode|relapse)\b", r"\bback (?:to|at) (?:work|uni|university|school|study)\b",
    r"\b(?:doing|feel|feeling) (?:so |much |a lot )?better (?:now|these days)\b", r"\bnow i(?:'m| am)\b",
    r"\bthese days\b",
])
ACTIVE = _rx([
    r"\b(?:they|people|the government|the cia|the fbi|my neighbou?rs?) (?:are|is|keep) (?:watching|following|tracking|monitoring|stalking|poisoning|hacking|recording) me\b",
    r"\bi (?:know|can prove) (?:that )?(?:they|the government|everyone|my family) (?:are|is)\b",
    r"\b(?:implants?|chip|microchip) in my (?:body|head|brain|teeth|arm)\b", r"\bv2k\b", r"\bdirected energy\b",
    r"\bi am (?:the chosen|god|jesus|the messiah|being targeted)\b", r"\bplease help me,? they\b",
    r"\bthey (?:can|are) (?:hear|read|reading|hearing) my thoughts\b", r"\bnobody believes me\b",
    r"\bgang\s?stalk(?:ing|ed|ers?)\b", r"\btargeted individuals?\b", r"\bvoice of god\b",
    r"\bgod (?:speaks|talks|is speaking|is talking) (?:to|through) me\b", r"\bi am being (?:watched|followed|tracked)\b",
])
EXPERIENCE = _rx([
    r"\bvoices?\b", r"\bhear(?:d|ing)\b", r"\bhallucinat", r"\bparanoi", r"\bdelusion", r"\bconvinced\b",
    r"\bwatching me\b", r"\bfollowing me\b", r"\btelepath", r"\bbroadcast", r"\bchosen\b", r"\bmessages?\b",
    r"\bsigns?\b", r"\bsimulation\b", r"\bgod\b", r"\bdemons?\b", r"\breading my mind\b", r"\bthoughts\b",
    r"\bmanic\b", r"\bmania\b", r"\beuphori", r"\bracing\b", r"\bdidn't sleep\b", r"\bno sleep\b", r"\bgrandios",
    r"\binvincible\b", r"\bmission\b", r"\bspecial\b", r"\bterrif", r"\bfear\b", r"\bscared\b", r"\bmeaning\b",
    r"\bconnected\b", r"\bpatterns?\b", r"\bcoincidences?\b", r"\breality\b",
])
# v11: how severe the state was (frank psychosis or psychotic mania, usually reaching hospital, police or
# involuntary care): the archive values insight into severe states above insight into mild ones
SEVERE = _rx([
    r"\b(?:psych(?:iatric)? ward|psych unit|mental (?:hospital|health unit)|inpatient|locked ward|psych ?(?:er|e\.r\.|emergency)|icu)\b",
    r"\b(?:sectioned|involuntar(?:y|ily)|committed|5150|72[- ]hour hold|baker act(?:ed)?|treatment order|on a section)\b",
    r"\b(?:restrain(?:ed|ts)|sedated|forcibly (?:medicated|injected)|injection in my|shot in (?:my|the) (?:butt|arm|leg))\b",
    r"\b(?:police|cops|ambulance|paramedics) (?:came|showed up|were called|took me|picked me up|found me|arrested me)\b",
    r"\b(?:catatoni[ac]\w*|mute for|couldn't (?:speak|move) for)\b",
    r"\b(?:full[- ]blown|severe|florid|acute) (?:psychosis|psychotic episode|mania|manic episode)\b",
    r"\b(?:psychotic break|manic psychosis|first[- ]episode psychosis|drug[- ]induced psychosis|postpartum psychosis)\b",
    r"\bi (?:truly |genuinely |really )?(?:thought|believed|was convinced) (?:that )?i was (?:god|jesus|the messiah|the antichrist|"
    r"the chosen one|a prophet|immortal|dead|in hell|in a simulation|being tested|the devil)\b",
    r"\bi (?:thought|believed) (?:that )?(?:the world|everyone|my family|the apocalypse) (?:was ending|was going to end|"
    r"were (?:actors|robots|replaced|impostors))\b",
    r"\b(?:command hallucinations?|voices (?:told|commanded|ordered) me to)\b",
    r"\b(?:ran|walked|wandered) (?:naked|into traffic|for miles|out of the house)\b", r"\bclozapine\b", r"\b(?:ect|electroconvulsive)\b",
    r"\b(?:lost|missing) (?:days|weeks|months) of\b", r"\bfor (?:days|weeks|months) i (?:couldn't|didn't|wasn't)\b",
])
# remembering the acute phase, or piecing it together from what others told them
RELAYED = _rx([
    r"\b(?:my )?(?:mum|mom|mother|dad|father|parents|wife|husband|partner|boyfriend|girlfriend|sister|brother|friends?|family|"
    r"roommate|flatmate)\b[^.!?]{0,30}\b(?:told|tells|said|says|later told) me (?:that )?i\b",
    r"\b(?:the )?(?:nurses?|doctors?|staff|psychiatrist|police|cops|paramedics)\b[^.!?]{0,20}\b(?:told|said to) me (?:that )?i\b",
    r"\b(?:apparently|reportedly) i\b", r"\bi (?:was|got) told (?:later )?(?:that )?i\b",
    r"\bi (?:later )?(?:found out|learned|learnt|heard) (?:later )?(?:that )?i (?:had|was|did|said|kept|tried|ran|called)\b",
    r"\bi (?:don't|do not|barely|hardly|can't|cannot) remember (?:most|much|any|a lot|large parts|chunks|the worst)\b",
    r"\b(?:i only|only) remember (?:bits|fragments|flashes|snippets|parts|pieces)\b", r"\bpieced (?:it )?together\b",
    r"\bfrom what (?:i've been|i was|they|people|my family|others|everyone) (?:told|said|tell)\b",
    r"\b(?:my|the) (?:medical |hospital )?(?:records|notes|chart|discharge summary) (?:say|said|says|show|showed|describe)\b",
    r"\b(?:they|people|everyone) (?:said|told me) i (?:was|kept|had been)\b",
])
# milder states: valuable elsewhere, but not what this archive is short of
MILD = _rx([
    r"\b(?:panic attacks?|social anxiety|generali[sz]ed anxiety|health anxiety)\b", r"\bintrusive thoughts?\b", r"\bocd\b",
    r"\bam i (?:psychotic|going crazy|schizophrenic|developing)\b", r"\bdo i have (?:psychosis|schizophrenia)\b",
    r"\bi (?:think|feel like|worry) i(?:'m| am| might be)? (?:becoming|getting|going) (?:psychotic|crazy|schizophrenic)\b",
    r"\b(?:hypnagogic|hypnopompic|sleep paralysis)\b", r"\bschizoid\b", r"\bavoidant\b", r"\bbpd\b|\bborderline\b",
    r"\bjust (?:a little|slightly|mildly) paranoid\b", r"\b(?:high|stoned) and (?:got|felt) paranoid\b",
])
QUESTION_ONLY = re.compile(r"^\s*(?:do|does|did|is|am|are|can|could|should|has|have|anyone|has anyone|will)\b[^.!]{0,160}\?\s*$", re.I)
# a family member as the subject of illness ("my son was diagnosed with schizophrenia"), not just mentioned
CARER = re.compile(
    r"\bmy (?:son|daughter|husband|wife|partner|boyfriend|girlfriend|mom|mum|mother|dad|father|brother|sister|"
    r"friend|child|kid|fianc[eé]e?)\b[^.!?]{0,40}\b(?:has|had|was|is|got|suffers|keeps|thinks|believes|hears|seems)\b"
    r"[^.!?]{0,60}\b(?:schizo\w*|bipolar|psychos\w*|psychotic|manic|mania|delusion\w*|voices|paranoi\w*|"
    r"hallucinat\w*|diagnos\w*|hospitali[sz]ed|sectioned|episode)", re.I)
LOGISTICS = re.compile(r"\b(?:\d+\s?mg|dosage|dose|side effects?|insurance|prescription|refill|copay|titrat)", re.I)
FIRST_PAST = re.compile(r"\bi (?:was|felt|thought|believed|heard|saw|knew|became|started|couldn't|didn't|had)\b", re.I)
# family and partners describing someone else's episode (collateral accounts)
THIRD_PAST = re.compile(r"\b(?:he|she|they) (?:was|were|started|stopped|would|kept|believed|thought|heard|said|became|"
                        r"told|couldn't|didn't|wouldn't|seemed|refused|insisted|accused|ran|left|called)\b", re.I)
FAMILY_CUES = _rx([
    r"\bfirst (?:signs?|episode)\b", r"\b(?:early|warning) signs?\b", r"\bwe (?:first )?noticed\b",
    r"\bstarted (?:acting|talking|saying|believing|accusing|hearing)\b", r"\bout of character\b",
    r"\bstopped (?:sleeping|eating|showering|going)\b", r"\bwithdr[ae]wn?\b", r"\bnot (?:him|her)self\b",
    r"\blooking back\b", r"\bin hindsight\b", r"\b(?:he|she)'?s? (?:doing )?(?:much )?better now\b",
    r"\b(?:he|she) (?:was )?(?:hospitali[sz]ed|admitted|sectioned)\b", r"\b(?:his|her) (?:psychiatrist|meds|medication)\b",
    r"\bthe person i knew\b", r"\bwatching (?:him|her|my)\b",
])


def _hits(rxs, text):
    """The phrases actually matched in the text (one per cue)."""
    out = []
    for r in rxs:
        m = r.search(text)
        if m:
            out.append(m.group(0).strip().lower())
    return out


def score_text(text: str | None, vote_pct: float | None = None) -> dict:
    t = text or ""
    words = len(t.split())
    h, n, r = _hits(HINDSIGHT, t), _hits(NARRATIVE, t), _hits(RECOVERY, t)
    a, e = _hits(ACTIVE, t), _hits(EXPERIENCE, t)
    o, ins = _hits(ONSET, t), _hits(INSIGHT, t)
    sev, rel, mild = _hits(SEVERE, t), _hits(RELAYED, t), _hits(MILD, t)
    narr = len(FIRST_PAST.findall(t)) / max(1, t.count(".") + t.count("\n") + 1)
    length = min(1.2, math.log1p(words) / math.log1p(600)) if words else 0.0
    # a rich first-person account that mentions a relative's diagnosis is still a first-person account
    fam_subject = bool(CARER.search(t))
    carer = fam_subject and len(h) + len(n) < 3
    third, first = len(THIRD_PAST.findall(t)), len(FIRST_PAST.findall(t))
    fo = _hits(FAMILY_CUES, t) if fam_subject else []
    family = fam_subject and words >= 80 and third >= 3 and third >= 0.8 * first and len(e) >= 1
    penalty = 0.0
    if QUESTION_ONLY.match(t.split("\n\n")[-1][:400]) and words < 150:
        penalty += 1.0
    if carer:
        penalty += 1.0
    if LOGISTICS.search(t) and not (h or n):
        penalty += 0.4
    core = (2.5 * min(len(h), 4) / 4 + 1.5 * min(len(n), 5) / 5 + 1.2 * min(len(r), 3) / 3
            + 1.0 * min(len(e), 6) / 6 + 0.5 * min(narr, 1.0) - penalty)
    score = core + 1.0 * length + 0.5 * (vote_pct or 0.0) - (0.8 if words < 60 else 0.0)
    retro = (len(h) >= 2 or (h and (r or len(n) >= 2)) or (len(n) >= 3 and len(e) >= 3)
             or (len(n) >= 2 and (r or len(e) >= 3)) or (r and len(e) >= 3 and words >= 150))
    if family:
        label = "family"               # a relative or partner describing someone else's illness
    elif a and not h:
        label = "gold dust"            # narrated from inside the belief, without hindsight
    elif retro and not carer:
        label = "nugget" if words >= 100 else "nugget (short)"
    else:
        label = ""
    # shortlist score for diamonds: retrospective depth plus onset and reflective-insight cues, favouring substance
    # v11: severe episodes and recalled (or relayed) acute phases first; mild-only material down
    diamond_pre = (core + 0.7 * min(len(o), 5) + 0.6 * min(len(ins), 5) + 1.0 * length
                   + 0.8 * min(len(sev), 4) + 0.9 * min(len(rel), 3) - (0.6 * min(len(mild), 3) if not sev else 0.0)
                   - (1.5 if words < 200 else 0.0) - (3.0 if label != "nugget" else 0.0))
    return {"score": round(score, 3), "core": round(core, 3), "label": label, "words": words,
            "hindsight": h + n, "recovery": r, "active": a, "experience": e, "onset": o, "insight": ins,
            "n_hindsight": len(h), "n_narrative": len(n), "carer": carer, "diamond_pre": round(diamond_pre, 3),
            "severe": sev, "relayed": rel, "n_severe": len(sev), "n_relayed": len(rel), "n_mild": len(mild),
            "family_cues": fo, "family_pre": round(1.2 * length + 0.6 * min(len(fo), 5) + 0.15 * min(len(e), 8)
                                                   + 0.5 * min(third / 10, 1.0), 3) if family else 0.0}


def dedupe(ranked: list[dict]) -> list[dict]:
    """Drop near-identical texts (cross-posts, reposts), keeping the highest-ranked copy."""
    seen, out = set(), []
    for d in ranked:
        key = re.sub(r"\W+", "", (d.get("text") or "").lower())[:240]
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def short(phrases: list[str], n: int = 5) -> str:
    seen, out = set(), []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            out.append(p[:40])
        if len(out) >= n:
            break
    return "; ".join(out)


# ---------------------------------------------------------------- harvesting
ASK_TITLE = re.compile(
    r"what (?:was|is|did|does) (?:your |it |the |a )?(?:psychosis|episode|mania|manic episode|delusions?|voices?|first episode|it)?\s*(?:like|feel)"
    r"|describe|your (?:experiences?|stories|story)|looking back|in hindsight|recovered|recovery|lived experience"
    r"|first episode|how did you (?:know|realise|realize|come out|get out|recover|get better)"
    r"|what were your (?:delusions|voices|hallucinations|beliefs)|tell (?:me|us) about|my story|what helped you"
    r"|strangest delusion|weirdest delusion|craziest|what (?:did|do) you (?:believe|think) (?:was|were) happening"
    r"|(?:first|early|warning) signs|(?:family members?|loved ones?|parents|partners|spouses|siblings|caregivers?) of",
    re.I)
PSYCH_TERM = re.compile(r"schizo|psychos|psychotic|bipolar|manic|mania|delusion|hallucinat|hearing voices|paranoi", re.I)
# v11: severe episodes and recalled acute phases first (new queries run before the ones already done)
EXTRA_ASK_QUERIES = ["psych ward", "psychotic break", "sectioned", "involuntary", "schizophrenia", "schizophrenic",
                     "psychosis", "psychotic", "bipolar", "manic", "delusions"]
TITLE_QUERIES = ["psych ward", "hospitalized", "hospitalised", "sectioned", "involuntary", "psychotic break",
                 "full blown", "manic episode", "catatonic", "what happened", "don't remember", "my episode",
                 "experience", "looking back", "recovered", "describe", "story", "delusions", "what was it like",
                 "first episode", "hindsight", "insight"]
HINDSIGHT_QUERIES = ['"told me I was"', '"apparently I"', '"I don\'t remember much"', '"psych ward"',
                     '"looking back"', '"in hindsight"', '"at the time I"', '"felt so real"', '"when I was psychotic"']


def flatten_tree(node, out: list[dict]) -> None:
    """Flatten an Arctic Shift / Reddit-style comment tree into a list of comment dicts."""
    if node is None or isinstance(node, str):
        return
    if isinstance(node, list):
        for n in node:
            flatten_tree(n, out)
        return
    if not isinstance(node, dict):
        return
    if node.get("kind") == "more":
        return
    if "data" in node and isinstance(node["data"], (dict, list)) and "body" not in node:
        d = node["data"]
        if isinstance(d, list):
            flatten_tree(d, out)
            return
        if "children" in d and "body" not in d:
            flatten_tree(d["children"], out)
            return
        node = d
    if "body" in node:
        out.append(node)
    flatten_tree(node.get("replies"), out)
    flatten_tree(node.get("children"), out)


class Harvester:
    def __init__(self, cfg: Config, store: Store, api: ArcticShiftAPI, *, max_threads: int = 40,
                 keyword_search: bool = True, log=print, extra_subs: list[str] | None = None, tick=None):
        self.cfg, self.store, self.api, self.log = cfg, store, api, log
        self.max_threads, self.keyword_search = max_threads, keyword_search
        self.subs = [s for s in cfg.seed_subs().get("labelled", [])]
        self.extra_subs = list(extra_subs or [])
        self.search_ok = True
        self.tick = tick or (lambda: None)

    def _get(self, endpoint, params, retries=1):
        try:
            return self.api.get(endpoint, params, max_retries=retries)
        except Exception as e:  # noqa: BLE001
            self.log(f"  harvest request skipped ({str(e)[:70]})")
            return None

    def _insert_posts(self, items, source):
        rows = [r for r in (normalise(x, "post", source) for x in items)
                if r and not self.cfg.is_excluded_author(r["author"])]
        self.store.insert_items(rows)
        meta = [(str(x.get("id")), int(x.get("num_comments") or 0)) for x in items if x.get("id")]
        if meta:
            self.store.con.executemany("INSERT OR REPLACE INTO post_meta VALUES (?, ?)", meta)
        return len(rows)

    def _search(self, deadline, queries, field, source, label, subs=None):
        if not (self.keyword_search and self.search_ok):
            return 0
        n = fails = 0
        for q in queries:
            for sub in (subs or self.subs):
                if time.monotonic() > deadline:
                    self.log(f"  {label}: +{n:,} posts (stopped at its time share)")
                    return n
                self.tick()
                data = self._get("/api/posts/search", {"subreddit": sub, field: q, "limit": 100,
                                                      "fields": POST_FIELDS})
                if data is None:
                    fails += 1
                    if fails >= 4 and n == 0:
                        self.log("  keyword search isn't working right now; carrying on without it")
                        self.search_ok = False
                        return n
                    continue
                items = data.get("data", []) if isinstance(data, dict) else (data or [])
                n += self._insert_posts(items, source)
        self.log(f"  {label}: +{n:,} posts")
        return n

    def candidate_threads(self, any_sub: bool = False) -> list[tuple[str, str, int]]:
        """Ask-threads not yet pulled. With any_sub, threads about psychosis or mania in any community count too
        (e.g. ones found in a writer's history), if they drew at least 10 comments."""
        subs = [s.lower() for s in self.subs + self.extra_subs] or ["__none__"]
        extra = {s.lower() for s in self.extra_subs}
        listed = set(subs)
        rows = self.store.con.execute(f"""
            SELECT i.id, i.title, coalesce(m.num_comments, 0) AS nc, i.subreddit
            FROM items i LEFT JOIN post_meta m ON m.id = i.id
            WHERE i.kind = 'post' AND i.title IS NOT NULL
              {"" if any_sub else "AND lower(i.subreddit) IN (SELECT unnest(?::VARCHAR[]))"}""",
            [] if any_sub else [subs]).fetchall()
        done = {r[0] for r in self.store.con.execute(
            "SELECT key FROM state WHERE key LIKE 'tree:%'").fetchall()}
        cands = []
        for pid, title, nc, sub in rows:
            if f"tree:{pid}" in done or not ASK_TITLE.search(title or ""):
                continue
            sl = (sub or "").lower()
            if sl not in listed:
                if not PSYCH_TERM.search(title or "") or (nc or 0) < 10:
                    continue    # other communities: only well-answered threads about psychosis or mania
            elif sl in extra and not PSYCH_TERM.search(title or ""):
                continue        # general Q&A communities: only threads about psychosis or mania
            if nc and nc < 5:
                continue
            cands.append((pid, sub, nc or 10))
        # biggest threads first, alternating subreddits
        by_sub: dict[str, list] = {}
        for c in sorted(cands, key=lambda c: -c[2]):
            by_sub.setdefault((c[1] or '').lower(), []).append(c)
        mixed = []
        for i in range(max((len(v) for v in by_sub.values()), default=0)):
            for v in by_sub.values():
                if i < len(v):
                    mixed.append(v[i])
        return mixed

    def pull_tree(self, post_id: str, source: str = "harvest:thread") -> int:
        data = self._get("/api/comments/tree", {"link_id": f"t3_{post_id}", "limit": 3000}, retries=2)
        self.store.set_state(f"tree:{post_id}", "done")
        if data is None:
            return 0
        flat: list[dict] = []
        flatten_tree(data.get("data", data) if isinstance(data, dict) else data, flat)
        rows = [r for r in (normalise(x, "comment", source) for x in flat)
                if r and not self.cfg.is_excluded_author(r["author"])]
        return self.store.insert_items(rows)

    def search_asks(self, deadline: float) -> None:
        self._search(deadline, TITLE_QUERIES, "title", "harvest:asks", "ask-thread search")
        if self.extra_subs:
            self._search(deadline, EXTRA_ASK_QUERIES, "title", "harvest:asks", "ask-threads in general Q&A subs",
                         subs=self.extra_subs)

    def pull_threads(self, deadline: float) -> int:
        threads = self.candidate_threads()[: self.max_threads]
        self.log(f"  {len(threads)} ask-threads to pull (e.g. 'what did your psychosis feel like?')")
        got = 0
        for k, (pid, sub, nc) in enumerate(threads, 1):
            if time.monotonic() > deadline:
                self.log(f"  time budget reached after {k - 1} threads")
                break
            self.tick()
            got += self.pull_tree(pid)
            if k % 25 == 0:
                self.log(f"  ... {k} threads, +{got:,} comments")
        self.log(f"  thread comments: +{got:,}")
        return got

    def search_hindsight(self, deadline: float) -> None:
        self._search(deadline, HINDSIGHT_QUERIES, "query", "harvest:hindsight", "hindsight-phrase search")

    def run(self, deadline: float) -> None:
        self.log(f"[nuggets] harvesting from {len(self.subs)} subreddits")
        self.search_asks(deadline)
        self.pull_threads(deadline)
        self.search_hindsight(deadline)


# ---------------------------------------------------------------- export helper
_SCORE_CACHE: dict[tuple, dict] = {}


def score_new(store: Store, seen: set, min_words: int = 40, keys: list | None = None) -> list[dict]:
    """Score only items not in `seen` (a set of (kind, id) that this function updates). With `keys`, only those
    candidates are considered (v8 passes the keys each job touched, instead of scanning the whole table).
    (DuckDB row ids are renumbered at checkpoints, so they can't serve as a watermark.)
    Returned dicts include the text."""
    if keys is None:
        keys = store.con.execute("SELECT kind, id FROM items").fetchall()
    fresh = list(dict.fromkeys(k for k in keys if k not in seen))
    if not fresh:
        return []
    seen.update(fresh)
    import pyarrow as pa
    store.con.register("_fresh", pa.table({"kind": [k for k, _ in fresh], "id": [i for _, i in fresh]}))
    try:
        rows = store.con.execute("""
            SELECT i.kind, i.id, i.author, i.subreddit, i.created_utc, i.link_id, i.source,
                   coalesce(i.title || chr(10) || chr(10), '') || coalesce(i.body, '') AS text
            FROM items i JOIN _fresh f ON f.kind = i.kind AND f.id = i.id""").fetchall()
    finally:
        store.con.unregister("_fresh")
    db, out = str(store.path), []
    for kind, id_, author, sub, ts, link_id, source, text in rows:
        if len(text or "") < min_words * 4 or (text or "").strip() in ("[removed]", "[deleted]"):
            continue
        key = (db, kind, id_)
        base = _SCORE_CACHE.get(key)
        if base is None:
            base = score_text(text, 0.0)
            _SCORE_CACHE[key] = base
        d = dict(base)
        d.update(kind=kind, id=id_, author=author, subreddit=sub, created_utc=ts, link_id=link_id, source=source,
                 text=text)
        out.append(d)
    return out


def cached_score(store: Store, kind: str, id_: str, text: str) -> dict:
    key = (str(store.path), kind, id_)
    base = _SCORE_CACHE.get(key)
    if base is None:
        base = score_text(text, 0.0)
        _SCORE_CACHE[key] = base
    return base


def rank_items(store: Store, min_words: int = 40) -> list[dict]:
    """Score every collected item; returns dicts sorted by score (raw author kept for joining).
    Scores are cached per item, so repeated calls (checkpoints, snowball rounds) only score new items."""
    rows = store.con.execute(f"""
        SELECT kind, id, author, subreddit, created_utc, score, source,
               coalesce(title || chr(10) || chr(10), '') || coalesce(body, '') AS text,
               percent_rank() OVER (PARTITION BY lower(subreddit), kind,
                                    year(to_timestamp(created_utc)) ORDER BY coalesce(score, 0)) AS vote_pct
        FROM items
        WHERE coalesce(body, '') NOT IN ('[removed]', '[deleted]')
          AND length(coalesce(title, '') || coalesce(body, '')) >= {min_words * 4}""").fetchall()
    db = str(store.path)
    out = []
    for kind, id_, author, sub, ts, votes, source, text, vp in rows:
        key = (db, kind, id_)
        base = _SCORE_CACHE.get(key)
        if base is None:
            base = score_text(text, 0.0)
            _SCORE_CACHE[key] = base
        final = round(base["score"] + 0.5 * (vp or 0.0), 3)
        if base["label"] or final >= 2.0 or base["core"] >= 1.8:
            d = dict(base)
            d.update(score=final, kind=kind, id=id_, author=author, subreddit=sub, created_utc=ts, votes=votes,
                     source=source, vote_pct=round(vp or 0, 2), text=text)
            out.append(d)
    out.sort(key=lambda d: -d["score"])
    return out
