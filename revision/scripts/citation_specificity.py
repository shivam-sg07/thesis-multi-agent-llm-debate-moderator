"""
revision/scripts/citation_specificity.py

How often do agents cite a SPECIFIC-looking document (a quoted title or a report
number) per condition? Pattern-based, no model calls. Specific citations are the
ones whose existence can be checked, and the ones a fabricating agent would invent.
Output: revision/results/citation_specificity.json
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ORG = r"(?:CBO|GAO|CRS|EIA|IEA|IMF|NBER|OECD|BLS|DHS|DOE|EPA|IPCC|Cato|Brookings|RAND|Heritage|Tax Foundation|World Bank|Pew|Urban Institute|Federal Reserve|Census)"
QUOTED_TITLE = re.compile(ORG + r"[^.\n]{0,60}?[“\"\*][A-Z][^”\"\*\n]{6,90}[”\"\*]")
REPORT_ID = re.compile(r"\b(?:GAO|CRS|CBO)[‑\-–]?\s?\d{2}[‑\-–]\d{3,6}\b|\b[RD]\d{5}\b|\bWP\s?\d{2}/\d+|\bw\d{5}\b")
ORG_YEAR = re.compile(ORG + r"[’']?s?\s*(?:\(?\s*)(?:19|20)\d\d|(?:19|20)\d\d\s+" + ORG)
rows = []
for f, label in [("runs/batch_mixed_20261002_112010.json", None), ("runs/sweep_external.json", "EXT")]:
    for blk in json.load(open(ROOT / f)):
        for r in blk["runs"]:
            cond = label or f"B{r['baseline']}"
            for rd in r["rounds"]:
                for t in rd["turns"]:
                    if t["agent_name"] == "Moderator" or t.get("is_repair"):
                        continue
                    x = t["content"]
                    rows.append({"condition": cond, "debate": f"{r['topic_slug']}|{r['run_id']}",
                                 "specific": bool(QUOTED_TITLE.search(x) or REPORT_ID.search(x)),
                                 "org_year": bool(ORG_YEAR.search(x))})
d = pd.DataFrame(rows)
deb = d.groupby(["condition", "debate"])[["specific", "org_year"]].mean().reset_index()
out = {"turns": {c: int((d.condition == c).sum()) for c in sorted(d.condition.unique())},
       "share_specific_pct": {c: round(100 * d[d.condition == c].specific.mean(), 1) for c in sorted(d.condition.unique())},
       "share_org_year_pct": {c: round(100 * d[d.condition == c].org_year.mean(), 1) for c in sorted(d.condition.unique())},
       "tests_specific_debate_level": {}}
for a, b in [("B4", "B1"), ("B4", "B2"), ("B4", "B3"), ("B3", "B1"), ("EXT", "B4")]:
    x, y = deb[deb.condition == a].specific, deb[deb.condition == b].specific
    u, p = stats.mannwhitneyu(x, y)
    dlt = ((x.values[:, None] > y.values[None, :]).sum() - (x.values[:, None] < y.values[None, :]).sum()) / (len(x) * len(y))
    out["tests_specific_debate_level"][f"{a}_vs_{b}"] = {"delta": round(float(dlt), 3), "p": round(float(p), 4)}
json.dump(out, open(ROOT / "revision/results/citation_specificity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
