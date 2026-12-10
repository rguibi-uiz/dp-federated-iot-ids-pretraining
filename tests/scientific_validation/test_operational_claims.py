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
    # Freeze round: the abstract bound must hold for EVERY corrected public-data setting (incl. 20% pools, eps 8),
    # computed exactly from the stored per-seed rates (scripts/operational_scope.py), not only for Table 11.
    import subprocess, sys
    subprocess.run([sys.executable, "scripts/operational_scope.py"], check=True, capture_output=True)
    scope = json.load(open("reports/final_freeze/operational_scope.json"))
    allmax = scope["all public-data settings"]
    assert allmax["edgeiiot"] < 0.2 and allmax["toniot"] < 0.2 and allmax["botiot"] < 0.5
    assert round(allmax["botiot"], 2) == 0.45                      # "reach at most 0.45" in Section 8
    t11 = scope["Table 11 settings (random 5%, other machines; eps 3)"]
    assert (round(t11["edgeiiot"], 2), round(t11["toniot"], 2)) == (0.08, 0.18)
    # Revision R1 (R1.3): the abstract now reports calibrated thresholds (tests/test_revision_r1_claims.py); the
    # fixed-threshold bound stays in Section 8 and must still hold for every public-data setting.
    assert "private models stay below 0.2 on Edge-IIoTset and TON-IoT" in TEX
    assert "reach at most 0.45 on Bot-IoT" in TEX and "(at most 0.08 and 0.18)" in TEX
    assert "every private model" not in TEX
    e, n, b = max(prec("edgeiiot")), max(prec("toniot")), max(prec("botiot"))   # Table 11 (Monte Carlo) values
    assert e < n < b and round(b, 2) == 0.32


def test_bot_iot_statement_in_section_8():
    bot = prec("botiot")
    nonpriv = prec("botiot", ("Non-private",))
    assert (round(min(bot), 2), round(max(bot), 2)) == (0.14, 0.32)
    assert (round(min(nonpriv), 2), round(max(nonpriv), 2)) == (0.50, 0.57)
    assert "on the easier Bot-IoT the private models reach 0.14--0.32 and the non-private model 0.50--0.57" in TEX
    assert "0.75--0.88" not in TEX.replace("from 0.75--0.88 to 0.14--0.32", "")   # only as the corrected-from value


def test_auc_vs_operational_example():
    t, b = T10[("toniot", "Public + DP")], T10[("toniot", "DP scratch")]
    assert (round(t["auc"], 3), round(b["auc"], 3), round(t["prec01"], 3), round(b["prec01"], 3)) == (0.978, 0.966, 0.135, 0.141)
    t, b = T10[("botiot", "Public + DP")], T10[("botiot", "DP scratch")]
    assert (round(t["auc"], 3), round(b["auc"], 3), round(t["prec01"], 2), round(b["prec01"], 2)) == (0.995, 0.990, 0.32, 0.16)
    assert "raises AUC (0.978 vs.\\ 0.966) but not precision at a 1\\% attack rate (0.135 vs.\\ 0.141)" in TEX


def test_no_universal_operational_failure_claims():
    """Sentences about operational precision or usability must name the datasets they apply to."""
    universal = re.compile(r"none of the evaluated detectors|all (evaluated )?(models|detectors)|every model|unusable|"
                           r"cannot be deployed|would be usable", re.I)
    for sent in re.split(r"(?<=[.;])\s", TEX):
        if universal.search(sent):
            assert re.search(r"Edge-IIoTset|TON-IoT|Bot-IoT", sent), sent[:160]
