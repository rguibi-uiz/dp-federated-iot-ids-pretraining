"""Qualitative operational claims in the manuscript must agree with Table 10 (reports/final_audit/table10_metrics.json).
Keyword screening is only a first pass; the flagged sentences were also reviewed manually."""
import json
import re

T10 = {(r["setting"], r["method"]): r for r in json.load(open("reports/final_audit/table10_metrics.json"))}
TEX = open("paper/main.tex").read()
PRIVATE = ("DP scratch", "Public + DP")


def prec(ds_prefix, methods=PRIVATE):
    return [r["prec01"] for (s, m), r in T10.items() if s.startswith(ds_prefix) and m in methods]


def test_abstract_operational_numbers():
    assert round(max(prec("edgeiiot")), 2) == 0.08
    assert round(max(prec("toniot")), 2) == 0.18
    bot = prec("botiot")
    assert (round(min(bot), 2), round(max(bot), 2)) == (0.75, 0.88)
    assert "at most 0.08 on Edge-IIoTset and 0.18 on TON-IoT, but 0.75--0.88 on the easier Bot-IoT" in TEX


def test_bot_iot_statement_in_section_8():
    r = {m: T10[("botiot_rand0.05", m)] for m in ("DP scratch", "Public + DP", "Non-private")}
    assert {round(r[m]["prec01"], 2) for m in PRIVATE} == {0.87, 0.88}
    assert {round(r[m]["f1_01"], 3) for m in PRIVATE} == {0.925}
    assert round(r["Non-private"]["prec01"], 2) == 0.98
    assert "private models reach 0.87--0.88 precision (F1 0.925) and the non-private model 0.98" in TEX


def test_no_universal_operational_failure_claims():
    """Sentences about operational precision or usability must name the datasets they apply to."""
    universal = re.compile(r"none of the evaluated detectors|all (evaluated )?(models|detectors)|every model|unusable|"
                           r"cannot be deployed|would be usable", re.I)
    for sent in re.split(r"(?<=[.;])\s", TEX):
        if universal.search(sent):
            assert re.search(r"Edge-IIoTset|TON-IoT|Bot-IoT", sent), sent[:160]
