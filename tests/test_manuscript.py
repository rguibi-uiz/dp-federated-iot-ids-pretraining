"""Manuscript consistency: every float is referenced, no undefined references or citations, and the
only open placeholder is the repository URL. Requires a prior paper/build.sh run."""
import re


def test_floats_referenced():
    tex = open("paper/main.tex").read()
    labels = set(re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{((?:fig|tab):[^}]+)\}", tex))
    assert labels and labels <= refs, labels - refs


def test_no_undefined_references_or_citations():
    log = open("paper/main.log", errors="ignore").read()
    assert "undefined" not in log.lower().replace("undefined control", ""), "undefined reference or citation"
    assert not re.search(r"^! ", log, re.M)


def test_only_known_placeholder():
    tex = open("paper/main.tex").read()
    assert re.findall(r"\[[^\]]*to be added[^\]]*\]", tex) == ["[repository URL to be added before submission]"]
    assert "exact privacy accounting" not in tex.lower()   # accountants give upper bounds, not exact losses
