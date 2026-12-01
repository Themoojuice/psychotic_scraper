import pytest

from corpus.labeller import analyse

POSITIVE = [
    # (text, expected category, expected confidence)
    ("I was diagnosed with schizophrenia in 2016.", "schizophrenia", "high"),
    ("I (24F) got diagnosed with bipolar 2 last year.", "bipolar_2", "high"),
    ("I've been officially diagnosed with schizoaffective disorder, bipolar type.", "schizoaffective", "high"),
    ("My psychiatrist diagnosed me with bipolar I after my second hospitalisation.", "bipolar_1", "high"),
    ("My official diagnosis is paranoid schizophrenia.", "schizophrenia", "high"),
    ("Before I was diagnosed with schizophrenia I thought the TV was talking to me.", "schizophrenia", "high"),
    ("I got dx'd with schizoaffective at 19", "schizoaffective", "high"),
    ("I was diagnosed with PTSD and bipolar disorder.", "bipolar", "high"),
    ("My diagnosis changed from bipolar to schizoaffective.", "schizoaffective", "high"),
    ("I was diagnosed with first episode psychosis in March.", "psychotic_disorder", "high"),
    ("I have schizophrenia and I've been stable for years.", "schizophrenia", "medium"),
    ("I live with bipolar disorder.", "bipolar", "medium"),
    ("I'm bipolar and it's been rough this week.", "bipolar", "medium"),
    ("My schizophrenia makes it hard to work.", "schizophrenia", "medium"),
    ("As someone with schizoaffective, this hits home.", "schizoaffective", "medium"),
    ("I had a psychotic episode in 2019.", "psychosis", "medium"),
    ("I'm a schizo lol", "schizo_slang", "low"),
    ("I've had drug-induced psychosis twice.", "substance_psychosis", "medium"),
    # from the first real run
    ("I was diagnosed Bipolar 2, then Bipolar 1, then Schizotypal, and then finally Schizophrenia this past year.",
     "schizophrenia", "high"),
    ("I'm also diagnosed with both ADHD and Bipolar II, and it took a long time.", "bipolar_2", "high"),
    ("So since I'm bipolar will I think like this FOREVER?!?", "bipolar", "medium"),
    ("I am a bipolar rugby player from Connecticut.", "bipolar", "medium"),
]

NEGATIVE = [
    "I was never diagnosed with schizophrenia.",
    "I wasn't diagnosed with bipolar, they said it was depression.",
    "Do I have schizophrenia?",
    "Could I be bipolar?",
    "I think I might have schizophrenia.",
    "I'm worried I have bipolar.",
    "I was misdiagnosed with bipolar.",
    "I was diagnosed with bipolar but it turned out to be BPD.",
    "My mom was diagnosed with schizophrenia when I was 10.",
    "My bipolar brother won't take his meds.",
    "My husband has schizoaffective disorder.",
    "If I had schizophrenia would I know?",
    "People with schizophrenia are more likely to be victims of violence.",
    "> I was diagnosed with schizophrenia",
    "I self-diagnosed with bipolar from TikTok.",
    "I'm not bipolar, just moody.",
    "I have BPD and anxiety.",
    "My BP 120/80 is fine.",
    "Bipolar I think is underdiagnosed in men.",
    # from the first real run
    "As someone with bipolar you can be more affected by grief.",
    "As a psychotic, what has been your experience with meditation?",
    'The problem is this sub gets a lot of "do I have schizophrenia" type posts.',
    'Others feel like you do and feel it is ok to say "I am bipolar".',
    "I haven't gotten a diagnosis yet but I have a strong inkling that im bipolar.",
    "I feel like I really wanted to believe I had bipolar when I was younger.",
    "Pretty sure I'm schizo, can't cope",
    "I'm really nervous, I was convinced I had bipolar & had experienced psychosis.",
]


@pytest.mark.parametrize("text,cat,conf", POSITIVE)
def test_positive(text, cat, conf):
    ds, _ = analyse(text)
    assert ds, f"missed: {text}"
    got = {(d.category, d.confidence) for d in ds}
    assert (cat, conf) in got, f"{text!r} -> {got}"


@pytest.mark.parametrize("text", NEGATIVE)
def test_negative(text):
    ds, _ = analyse(text)
    assert not ds, f"false positive: {text!r} -> {[(d.category, d.confidence, d.pattern) for d in ds]}"


def test_previous_dx_not_labelled():
    ds, _ = analyse("My diagnosis changed from bipolar to schizoaffective.")
    assert {d.category for d in ds} == {"schizoaffective"}


def test_third_party_recorded():
    _, tp = analyse("My mom was diagnosed with schizophrenia when I was 10.")
    assert tp and tp[0].category == "schizophrenia"


def test_repeated_sentence_counts_once():
    ds, _ = analyse("I am bipolar, I am bipolar, I am bipolar.")
    assert len(ds) == 1
