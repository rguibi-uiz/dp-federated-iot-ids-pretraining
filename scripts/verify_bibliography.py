"""Verify cited references against Crossref and add DOIs only for close, year-consistent matches.

For every entry cited in paper/main.aux: an existing DOI is resolved and its registered title compared; an entry
without a DOI is searched by title (+ first author). A DOI is accepted only if the normalized title similarity is
>= 0.93 and the year differs by at most 1 (conference vs proceedings year). arXiv preprints are not searched
(their DOIs are registered with DataCite, not Crossref). Writes reports/final_audit/bibliography_audit.csv and,
with --apply, adds accepted DOIs to paper/refs.bib.
"""
import csv
import difflib
import json
import re
import subprocess
import sys
import time
import urllib.parse


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"[{}\\]", "", s.lower())).strip()


def crossref(url):
    out = subprocess.run(["curl", "-s", "-m", "25", url], capture_output=True, text=True).stdout
    return json.loads(out)["message"] if out.startswith("{") else None


def entries():
    bib = open("paper/refs.bib").read()
    cited = set(k for line in open("paper/main.aux") for k in re.findall(r"\\citation\{([^}]+)\}", line) for k in k.split(","))
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
        typ, key, body = m.groups()
        if key not in cited:
            continue
        f = dict((k.lower(), v.strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body))
        out[key] = dict(type=typ, **f)
    return out


def main(apply):
    rows, accepted = [], {}
    for key, e in sorted(entries().items()):
        title, year = e.get("title", ""), int(re.sub(r"\D", "", e.get("year", "0"))[:4] or 0)
        venue = e.get("journal", "") + e.get("booktitle", "")
        row = dict(key=key, title=title[:90], year=year, existing_doi=e.get("doi", ""), crossref_doi="",
                   crossref_title="", similarity="", status="")
        if e.get("doi"):
            m = crossref("https://api.crossref.org/works/" + urllib.parse.quote(e["doi"]))
            t = (m or {}).get("title", [""])[0]
            sim = difflib.SequenceMatcher(None, norm(t), norm(title)).ratio()
            row.update(crossref_doi=e["doi"], crossref_title=t[:90], similarity=f"{sim:.2f}",
                       status="DOI VERIFIED" if sim >= 0.85 else "DOI TITLE MISMATCH: CHECK")
        elif "arxiv" in venue.lower():
            row["status"] = "arXiv preprint: not checked (DataCite)"
        else:
            author = re.split(r",| and ", e.get("author", ""))[0]
            q = urllib.parse.urlencode({"query.bibliographic": re.sub(r"[{}]", "", title), "query.author": author,
                                        "rows": 3, "select": "DOI,title,issued"})
            m = crossref("https://api.crossref.org/works?" + q)
            best = None
            for it in (m or {}).get("items", []):
                t = it.get("title", [""])[0]
                y = it.get("issued", {}).get("date-parts", [[0]])[0][0] or 0
                sim = difflib.SequenceMatcher(None, norm(t), norm(title)).ratio()
                if best is None or sim > best[0]:
                    best = (sim, it["DOI"], t, y)
            if best and best[0] >= 0.93 and abs(best[3] - year) <= 1:
                row.update(crossref_doi=best[1], crossref_title=best[2][:90], similarity=f"{best[0]:.2f}",
                           status="DOI ADDED (verified match)")
                accepted[key] = best[1]
            elif best:
                row.update(crossref_doi=best[1], crossref_title=best[2][:90], similarity=f"{best[0]:.2f}",
                           status="NO CONFIDENT MATCH: manual check")
            else:
                row["status"] = "NOT FOUND: manual check"
        rows.append(row)
        time.sleep(0.3)
    with open("reports/final_audit/bibliography_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if apply and accepted:
        bib = open("paper/refs.bib").read()
        for key, doi in accepted.items():
            bib = re.sub(r"(@\w+\{" + re.escape(key) + r",)", r"\1\n  doi = {" + doi + "},", bib, count=1)
        open("paper/refs.bib", "w").write(bib)
    from collections import Counter
    print(Counter(r["status"] for r in rows))


if __name__ == "__main__":
    main("--apply" in sys.argv)
