"""First-person diagnosis self-disclosure detector.

Design goal: precision over recall. A user is labelled from what they say about
themselves ("I was diagnosed with schizoaffective disorder"), never from which
subreddit they post in. Third-party mentions ("my mum has bipolar") are recorded
separately so likely carers can be flagged rather than mislabelled.

Confidence tiers
  high   — explicit diagnosis statement with a first-person subject
  medium — "I have / live with / suffer from X", "I'm bipolar", "my schizophrenia",
           "as someone with X"
  low    — slang ("I'm schizo")
"""
from __future__ import annotations

import re
from dataclasses import dataclass

I = re.IGNORECASE

# ---------------------------------------------------------------- conditions
# Order matters: more specific patterns first; overlaps resolve to the earlier one.
_ROMAN_I = (r"(?:1|one|(?-i:I)(?=\s*(?:$|[.,;:)!?/]|(?:disorder|and|with|after|in|at|when|since|last|"
            r"about|for|from|but|so|which|that|back|years?|ago|too|as|or|myself|meds|diagnos\w*)\b)))")
CONDITIONS: list[tuple[str, str, str]] = [
    ("schizoaffective", "sz_spectrum",
     r"schizo[\s\-]?affective(?:\s+disorder)?(?:[\s,\-–(]*(?:bipolar|depressive)(?:[\s\-]+type)?\)?)?"),
    ("schizophreniform", "sz_spectrum", r"schizophreniform(?:\s+disorder)?"),
    ("schizophrenia", "sz_spectrum",
     r"(?:(?:paranoid|undifferentiated|disorgani[sz]ed|catatonic|residual|treatment[\s\-]resistant)\s+)?"
     r"schizophreni(?:a|c)s?"),
    ("delusional_disorder", "sz_spectrum", r"delusional\s+disorder"),
    ("substance_psychosis", "other_psychosis",
     r"(?:drug|substance|meth|amphetamine|weed|cannabis|marijuana|thc|stimulant|alcohol|ketamine|"
     r"lsd|psychedelic|steroid)[\s\-]induced\s+psycho(?:sis|tic\s+disorder)"),
    ("postpartum_psychosis", "other_psychosis", r"post[\s\-]?partum\s+psychosis|puerperal\s+psychosis"),
    ("psychotic_disorder", "sz_spectrum",
     r"(?:brief|unspecified|other\s+specified)\s+psychotic\s+disorder|psychotic\s+disorder(?:\s+nos)?|"
     r"psychosis\s+nos|unspecified\s+psychosis|first[\s\-]episode\s+psychosis"),
    ("bipolar_2", "bipolar",
     r"bipolar(?:\s+disorder)?(?:\s+type)?[\s\-]?(?:2|ii|two)\b|\bbp[\s\-]?(?:2|ii)\b"),
    ("bipolar_1", "bipolar",
     rf"bipolar(?:\s+disorder)?(?:\s+type)?[\s\-]?{_ROMAN_I}|\bbp[\s\-]?1\b"),
    ("bipolar", "bipolar",
     r"bipolar(?:\s+affective)?(?:\s+disorder)?|\bbpad\b|manic[\s\-]depressi(?:on|ve(?:\s+(?:illness|disorder))?)"),
    ("psychosis", "psychosis_state", r"psychosis|psychotic(?:\s+(?:episodes?|breaks?))?"),
    ("schizo_slang", "sz_spectrum", r"\bschizo\b"),
]
_COND_RES = [(c, g, re.compile(rx, I)) for c, g, rx in CONDITIONS]
PREFILTER = re.compile(r"schizo|bipolar|psychos|psychotic|manic|bpad|delusional\s+disorder|\bbp[\s\-]?(?:1|2|ii)\b", I)
PREFILTER_SQL = r"schizo|bipolar|psychos|psychotic|manic|bpad|delusional disorder|bp ?(1|2|ii)"

REL = (r"(?:mom|mum|mother|dad|father|brother|sister|son|daughter|wife|husband|partner|spouse|"
       r"boyfriend|girlfriend|bf|gf|fianc[eé]e?|friend|ex|uncle|aunt|auntie|cousin|grandma|"
       r"grandmother|grandpa|grandfather|nan|nana|roommate|flatmate|housemate|parent|sibling|"
       r"child|kid|family\s+member|relative|patient|client|coworker|co-worker|colleague|"
       r"neighbou?r|step\w+|twin|niece|nephew|loved\s+one)s?")

# ---------------------------------------------------------------- anchors
W = r"[\w'\-/]+,?"                       # one filler word
DIAG_VERB = re.compile(
    r"\b(?P<verb>(?:re-?)?diagnosed|diagnosis|dx'?d|dxed|dx)\b(?P<me>\s+me)?"
    r"(?:\s*(?:of|with|as|was|is|:|-|w/|having|as\s+having|being))*\s*"
    rf"(?:{W}\s+){{0,3}}$", I)
FIRST_PERSON_SUBJ = re.compile(rf"\b(?P<s>i|i've|ive|i'm|im|i'd|me)\b(?P<gap>(?:\s+{W}){{0,6}})\s*$", I)
MY_DX = re.compile(r"\bmy\s+(?:(?:official|formal|current|actual|new|latest|original|first|initial|"
                   r"final|working|main|primary|updated)\s+)?$", I)
HAVE_ANCHOR = re.compile(
    r"\b(?:i|i've|ive|i'd)\s+"
    r"(?:(?:also|actually|still|personally|now|really|currently|have|had|been|was|do|did|"
    r"definitely|literally|apparently|officially)\s+){0,3}"
    r"(?:have|had|having|live\s+with|living\s+with|lived\s+with|suffer(?:ed)?\s+from|suffering\s+from|"
    r"struggle\s+with|struggling\s+with|struggled\s+with|deal\s+with|dealing\s+with|got|developed|"
    r"was\s+born\s+with|battle|battling|manage|managing|cope\s+with|coping\s+with)\s+"
    r"(?:(?:a|an|full[\s\-]blown|severe|mild|chronic|rapid[\s\-]cycling|diagnosed|medicated|"
    r"treatment[\s\-]resistant|untreated|really|pretty|quite|several|multiple|many|\d+)\s+){0,2}$", I)
IAM_ANCHOR = re.compile(
    r"\b(?:i'm|im|i\s+am|i've\s+been|ive\s+been|i\s+have\s+been|i\s+was)\s+"
    r"(?:(?:also|a|an|diagnosed|clinically|severely|officially|still|currently|just)\s+){0,2}$", I)
MY_ANCHOR = re.compile(r"\bmy\s+(?:own\s+)?$", I)
AS_ANCHOR = re.compile(
    r"\bas\s+(?:a|an|someone|somebody|a\s+person|a\s+fellow|one|a\s+guy|a\s+girl|a\s+woman|a\s+man)\s*"
    r"(?:(?:with|who\s+has|living\s+with|diagnosed\s+with|who\s+lives\s+with|who\s+suffers\s+from)\s+)?"
    r"(?:(?:fellow|diagnosed)\s+)?$", I)
ADJECTIVAL = {"schizophrenia", "schizoaffective", "bipolar", "bipolar_1", "bipolar_2", "psychosis", "schizo_slang"}

NEG = re.compile(r"\b(?:not|never|no\s+longer|without|no)\b|n't\b", I)
HEDGE = re.compile(r"\b(?:think|thought|wonder|wondering|worried|afraid|scared|fear|suspect|maybe|"
                   r"might|may|could|would|should|possibly|probably|if|whether|unless|potentially|"
                   r"possible|likely|unsure|hope|doubt|suppose|imagine|pretend|pretending|inkling|convinced|"
                   r"believe|believed|pretty\s+sure|wanted\s+to|"
                   r"self[\s\-]?diagnos\w*|undiagnosed)\b", I)
MISDIAG = re.compile(r"misdiagnos|wrongly|falsely|incorrectly|mistakenly|wrong\s+diagnosis|ruled?\s+out|"
                     r"self[\s\-]?diagnos", I)
REVISED_AFTER = re.compile(r"^[^.]{0,40}\b(?:but|then|until|later)\b[^.]{0,40}\b(?:turned\s+out|actually|"
                           r"wrong|changed|rediagnosed|re-diagnosed|misdiagnos|removed|taken\s+off)", I)
QUESTION_START = re.compile(r"(?:^|[\s,])(?:do|did|could|can|would|should|am|is|was|have|has|does|will|"
                            r"might)\s+i\b", I)
THIRD_PERSON = re.compile(rf"\b(?:my|our|his|her|their)\s+(?:(?:older|younger|little|big|late|adult|"
                          rf"teenage|best|ex|step)\s+)?{REL}\b", I)
REL_AFTER = re.compile(rf"^\s*{REL}\b", I)
DX_CHANGE = re.compile(
    r"\b(?:diagnosis|dx)\s+(?:was\s+|got\s+|has\s+been\s+|had\s+been\s+)?"
    r"(?:changed|switched|updated|upgraded|revised|moved)\s+(?:from\s+[^.]{0,50}?\s+)?(?:to|into)\s*"
    rf"(?:{W}\s+){{0,2}}$", I)
ONLY_ONE = re.compile(r"\b(?:am\s+i|is\s+it\s+just\s+me|anyone\s+else)\b[^?]{0,30}\b(?:only\s+one|who|that)\b", I)
FROM_TO = re.compile(r"\bfrom\s+(?:[\w'\-]+\s+){0,3}$", I)
TO_AFTER = re.compile(r"^\s*(?:disorder\s*)?(?:to|into)\b", I)

SECOND_PERSON_AFTER = re.compile(r"^[^.?!]{0,30}\b(?:you|your|you're)\b", I)
QUOTED = re.compile(r'"[^"\n]{1,200}"')
CHAIN_BEFORE = re.compile(r"\b(?:then|later|finally|eventually|now|currently|and)\s+(?:[\w\-]+\s+){0,2}$", I)
AGE_TAG = re.compile(r"\(\s*(?:\d{1,2}\s*[mfnb]?|[mfnb]\s*\d{1,2}|\d{1,2}\s*(?:yo|y/o))\s*\)|\[\s*\d{1,2}\s*[mf]?\s*\]", I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class Disclosure:
    category: str
    group: str
    confidence: str     # high | medium | low
    pattern: str        # which anchor fired
    matched: str        # matched condition text
    sentence: str


@dataclass
class ThirdParty:
    category: str
    sentence: str


def _clean(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # drop quoted lines (Reddit '>' quotes) — usually someone else's words
    text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(("&gt;", ">")))
    text = AGE_TAG.sub(" ", text)
    return text


def _conditions(sentence: str):
    found = []
    for cat, grp, rx in _COND_RES:
        for m in rx.finditer(sentence):
            found.append((m.start(), m.end(), cat, grp, m.group(0)))
    found.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    # resolve overlaps preferring earlier CONDITIONS entries
    order = {c: i for i, (c, _, _) in enumerate(CONDITIONS)}
    chosen: list[tuple] = []
    for f in sorted(found, key=lambda t: (order[t[2]], t[0])):
        if all(f[1] <= c[0] or f[0] >= c[1] for c in chosen):
            chosen.append(f)
    return sorted(chosen)


def _tail_words(s: str, n: int) -> str:
    parts = s.split()
    return " ".join(parts[-n:])


def _classify(sentence: str, start: int, end: int, cat: str) -> tuple[str, str] | str | None:
    """Return (confidence, pattern) for a first-person disclosure, 'third' for a third-party
    mention, or None."""
    pre = sentence[max(0, start - 300):start]   # anchors only need nearby context
    post = sentence[end:end + 80]
    tail = _tail_words(pre, 12)
    is_q = sentence.rstrip().endswith("?") and not ONLY_ONE.search(sentence)

    # "my bipolar mum" / "his schizophrenia"
    if REL_AFTER.match(post) and re.search(r"\b(?:my|our)\s+(?:own\s+)?$", pre, I):
        return "third"
    if THIRD_PERSON.search(tail):
        return "third"
    # old diagnosis in "changed from X to Y"
    if FROM_TO.search(pre) and TO_AFTER.match(post):
        return None
    if MISDIAG.search(tail) or REVISED_AFTER.match(post):
        return None

    # ---- high: "my diagnosis changed from X to Y" -> Y
    c = DX_CHANGE.search(pre)
    if c and MY_DX.search(pre[:c.start()]):
        return ("high", "my_diagnosis_changed")
    # ---- high: diagnosis statements
    m = DIAG_VERB.search(pre)
    if m and cat != "schizo_slang":
        before = pre[:m.start()]
        if m.group("me"):
            # "<someone> diagnosed me with" — check the clause isn't hedged/negated
            seg = _tail_words(before, 6)
            if not (NEG.search(seg) or HEDGE.search(seg) or (is_q and QUESTION_START.search(seg))):
                return ("high", "diagnosed_me")
            return None
        if m.group("verb").lower() in ("diagnosis", "dx") and MY_DX.search(before):
            return ("high", "my_diagnosis")
        s = FIRST_PERSON_SUBJ.search(before)
        if s:
            seg = s.group("gap") or ""
            lead = _tail_words(before[:s.start()], 4)
            if NEG.search(seg) or HEDGE.search(seg) or HEDGE.search(lead):
                return None
            if is_q and (QUESTION_START.search(before[max(0, s.start() - 12):]) or QUESTION_START.search(lead + " " + s.group("s"))):
                return None
            if re.match(r"\s*(?:my|our|his|her|their)\b", seg, I):
                return None
            return ("high", "i_diagnosed")
        return None

    # ---- medium / low
    lead = _tail_words(pre, 14)
    clause = re.split(r"[,;:]|\bbut\b|\band\b", lead)[-1] if lead else ""
    hedged = bool(HEDGE.search(clause) or NEG.search(clause) or (is_q and QUESTION_START.search(clause)))
    if cat == "schizo_slang":
        if IAM_ANCHOR.search(pre) and not hedged:
            return ("low", "im_schizo")
        return None
    if hedged:
        return None
    if HAVE_ANCHOR.search(pre):
        return ("medium", "i_have")
    if cat in ADJECTIVAL and IAM_ANCHOR.search(pre):
        return ("medium", "i_am")
    if MY_ANCHOR.search(pre):
        if REL_AFTER.match(post):
            return "third"
        return ("medium", "my_condition")
    if AS_ANCHOR.search(pre):
        if SECOND_PERSON_AFTER.match(post):     # "As someone with bipolar, you…" addresses the reader
            return None
        return ("medium", "as_someone_with")
    return None


def analyse(text: str | None) -> tuple[list[Disclosure], list[ThirdParty]]:
    if not text or not PREFILTER.search(text):
        return [], []
    disclosures: list[Disclosure] = []
    third: list[ThirdParty] = []
    seen: set[tuple[str, str]] = set()
    for sentence in SENT_SPLIT.split(_clean(text)):
        sentence = sentence.strip()
        if len(sentence) < 6 or not PREFILTER.search(sentence):
            continue
        quoted = [(m.start(), m.end()) for m in QUOTED.finditer(sentence)]
        had_high = False
        for start, end, cat, grp, matched in _conditions(sentence)[:12]:   # cap spammy sentences
            if any(a <= start and end <= b for a, b in quoted):
                continue        # inside quotation marks: someone else's words or a generic phrase
            r = _classify(sentence, start, end, cat)
            if r is None and had_high and cat != "schizo_slang" and CHAIN_BEFORE.search(sentence[max(0, start - 60):start]):
                r = ("high", "dx_chain")    # "diagnosed bipolar 2, then bipolar 1, then finally schizophrenia"
            if r is None:
                continue
            if r == "third":
                third.append(ThirdParty(cat, sentence[:500]))
                continue
            conf, pattern = r
            had_high = had_high or conf == "high"
            if (cat, sentence) in seen:
                continue
            seen.add((cat, sentence))
            disclosures.append(Disclosure(cat, grp, conf, pattern, matched, sentence[:500]))
    return disclosures, third
