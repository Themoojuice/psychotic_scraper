"""Topic tags: what an account describes (voices, persecution, catatonia...).

Gemini tags the posts it judges. Everything else gets these keyword rules, which are rougher but cover every
exported account. The reader (docs/reader/index.html) holds the same rules for files loaded from a device;
tests/test_topics.py checks the two copies match. A topic applies when at least `need` of its patterns match.
"""
from __future__ import annotations

import re

# (slug, label, need, patterns) -- patterns run on lower-cased text
TOPICS: list[tuple[str, str, int, list[str]]] = [
    ('voices', 'Voices & hallucinations', 1, [
        r"\bhear(?:d|ing)? (?:voices?|whispers?|my name|someone)",
        r"\bvoices? (?:told|telling|said|saying|in my head|would|were)",
        r"\bhallucinat",
        r"\bsaw (?:things|shadows?|people|figures?|faces) (?:that|who)",
    ]),
    ('persecution', 'Persecution & paranoia', 1, [
        r"\bparanoi",
        r"\bpersecut",
        r"\bbeing (?:watched|followed|tracked|poisoned|monitored|spied on)",
        r"\bout to get me",
        r"\bgang ?stalk",
        r"\bplot(?:ting)? against",
        r"\bpoison(?:ed|ing)? (?:me|my food|my drink)",
    ]),
    ('reference', 'Reference & special meaning', 1, [
        r"\bideas? of reference|\breferential",
        r"\b(?:messages?|signs?) (?:meant )?(?:for|to) me",
        r"\b(?:tv|radio|songs?|news|people) (?:was|were) (?:talking|speaking) (?:about|to) me",
        r"\beverything (?:had|was) (?:a )?(?:meaning|connected|a sign)",
        r"\b(?:hidden|special|secret) meaning",
        r"\bsynchronicit",
    ]),
    ('grandiosity', 'Grandiosity & mania', 1, [
        r"\bgrandios",
        r"\bmanic\b|\bmania\b|\bhypomani",
        r"\bi was (?:god|jesus|the messiah|a prophet|chosen|invincible|a genius|immortal)",
        r"\b(?:special|secret) mission\b|\bsave the world",
        r"\bracing thoughts",
        r"\bspending spree|\beuphori",
    ]),
    ('thought', 'Thought insertion, broadcast & mind-reading', 1, [
        r"\bthought (?:insertion|broadcast|withdrawal)",
        r"\b(?:read|reading|hear|hearing) my (?:mind|thoughts)",
        r"\bbroadcast\w* my thoughts",
        r"\bthoughts (?:were )?(?:put|inserted|being put|taken) (?:in|into|out)",
        r"\btelepath",
        r"\bthoughts (?:weren't|were not) my own",
    ]),
    ('passivity', 'Passivity & being controlled', 1, [
        r"\b(?:something|someone|they|it) (?:was|were) controlling (?:me|my)",
        r"\bmind control",
        r"\bpuppet",
        r"\bimplant(?:ed|s)?\b|\bmicrochip",
        r"\bnot in control of my (?:body|actions|movements)",
        r"\bmade me (?:do|say|move) things",
    ]),
    ('religious', 'Religious & spiritual', 2, [
        r"\bgod\b",
        r"\bjesus|\bchrist\b",
        r"\bsatan|\bthe devil|\bdemons?\b",
        r"\bangels?\b",
        r"\bmessiah|\bprophet",
        r"\bspiritual",
        r"\brapture|\bend times|\bapocalyps|\bantichrist",
        r"\bpossess(?:ed|ion)",
    ]),
    ('unreality', 'Derealisation & depersonalisation', 1, [
        r"\bdereali[sz]|\bdepersonali[sz]",
        r"\bnothing (?:felt|seemed|was) real",
        r"\bfelt like (?:a|i was in a) (?:dream|movie|simulation|video game)",
        r"\bliving in a (?:simulation|dream|movie|video game)",
        r"\bdetached from (?:myself|reality|my body)",
        r"\bwatching myself from",
    ]),
    ('catatonia', 'Catatonia', 1, [
        r"\bcatatoni",
        r"\bcouldn't move\b|\bfroze for hours",
        r"\bstopped (?:talking|moving|speaking) (?:for|completely)",
        r"\bmutism|\bwent mute",
        r"\bstupor",
        r"\bwaxy|\bposturing",
    ]),
    ('negative', 'Negative symptoms', 1, [
        r"\bnegative symptoms?",
        r"\bflat affect|\bblunted",
        r"\banhedoni",
        r"\bavolition|\bamotivation",
        r"\bcouldn't feel (?:anything|emotions?)",
        r"\bemotionally (?:numb|flat|dead)",
        r"\bpoverty of speech|\balogia",
    ]),
    ('disorganised', 'Disorganisation', 1, [
        r"\bdisorgani[sz]",
        r"\bword salad",
        r"\bthought disorder",
        r"\bcouldn't (?:form sentences|follow a conversation|think straight|string a sentence)",
        r"\bincoherent",
        r"\bthoughts (?:were|felt) (?:jumbled|scrambled|fragmented)",
    ]),
    ('substance', 'Substance-linked', 1, [
        r"\bweed\b|\bcannabis|\bmarijuana|\bthc\b|\bedibles?\b",
        r"\blsd\b|\bacid trip|\bshrooms|\bpsilocybin|\bmushrooms\b|\bdmt\b|\bpsychedelic",
        r"\bmeth\b|\bamphetamine|\bcocaine|\bketamine|\bmdma|\bspice\b",
        r"\b(?:drug|substance)[- ]induced",
    ]),
    ('perinatal', 'Postpartum & perinatal', 1, [
        r"\bpost-?partum|\bperinatal|\bpuerperal",
        r"\bafter (?:giving birth|the birth)",
        r"\bwhile pregnant|\bduring (?:my )?pregnancy",
    ]),
    ('prodrome', 'Early warning signs', 1, [
        r"\bprodrom",
        r"\bfirst signs?\b|\bearly (?:signs?|warning)|\bwarning signs?",
        r"\bin the (?:weeks|months|days) (?:before|leading up)",
        r"\bcrept up|\bslowly (?:started|began)|\bsubtle",
        r"\bbefore it (?:got bad|all started|started)",
    ]),
    ('suicidality', 'Suicidal thoughts & self-harm', 1, [
        r"\bsuicid",
        r"\bkill (?:myself|himself|herself)",
        r"\bend(?:ed)? my (?:own )?life|\btake my (?:own )?life",
        r"\bself[- ]harm|\bcutting myself",
        r"\bwanted to die",
    ]),
    ('insight', 'Insight returning & recovery', 2, [
        r"\binsight\b",
        r"\brealised|\brealized",
        r"\blooking back|\bin hindsight",
        r"\bnow i (?:know|understand|realise|realize)",
        r"\brecover(?:ed|y|ing)|\bremission",
        r"\bi'm (?:doing )?(?:much )?(?:better|well|stable) now",
    ]),
    ('treatment', 'Medication & treatment', 2, [
        r"\bantipsychotics?|\bmeds\b|\bmedication",
        r"\babilify|\baripiprazole|\brisperid|\bolanzapine|\bzyprexa|\bquetiapine|\bseroquel|\bclozapine|\bhaloperidol|\bhaldol|\binvega|\bpaliperidone",
        r"\blithium|\bdepakote|\bvalproate|\blamotrigine|\blamictal",
        r"\bpsychiatrist|\btherap(?:y|ist)",
        r"\bside effects?|\bdepot|\binjection",
    ]),
    ('hospital', 'Hospital, police & involuntary care', 1, [
        r"\bhospitali[sz]",
        r"\bpsych(?:iatric)? (?:ward|hospital|unit)|\binpatient",
        r"\bsectioned|\binvoluntar|\b5150\b|\bbaker act|\bcommitted me|\bgot committed",
        r"\bpolice\b|\bcops\b|\barrested",
        r"\brestrain(?:ed|ts)|\bsedated",
    ]),
]
LABELS = {slug: label for slug, label, _, _ in TOPICS}
_COMPILED = [(slug, need, [re.compile(p) for p in pats]) for slug, _, need, pats in TOPICS]


def keyword_topics(text: str) -> list[str]:
    """Topic slugs whose keyword rules match the text, in the standard order."""
    t = (text or "").lower()
    out = []
    for slug, need, rxs in _COMPILED:
        hits = 0
        for rx in rxs:
            if rx.search(t):
                hits += 1
                if hits >= need:
                    out.append(slug)
                    break
    return out


def join(slugs) -> str:
    return ",".join(slugs)
