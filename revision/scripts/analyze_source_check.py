"""
revision/scripts/analyze_source_check.py

Run after filling in revision/results/source_check/sheet.csv by hand
(columns "source_exists (yes/no/unclear)" and
"source_says_it (yes/partly/no/cannot_verify)"). Joins the blind sheet with
key.csv (item -> condition) and the agent model, and reports per condition:
  - % of cited sources that exist / don't / unclear
  - % where the source says what the agent claims (yes / partly / no / cannot_verify)
  - "verified" = exists AND says it (yes)        "fabricated" = does not exist
  - Fisher exact tests B4 vs each other condition on verified and fabricated
Rows left blank are skipped (so it works on a partly filled sheet).
Writes revision/results/source_check/source_check_results.json

  venv/bin/python revision/scripts/analyze_source_check.py [--sheet path/to/sheet.csv]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "revision/results/source_check"
ap = argparse.ArgumentParser()
ap.add_argument("--sheet", default=str(D / "sheet.csv"))
ap.add_argument("--out", default=str(D / "source_check_results.json"))
a = ap.parse_args()

if a.sheet.endswith((".xlsx", ".xls")):
    raw = pd.read_excel(a.sheet, header=None)
    hdr = next(i for i, r in raw.iterrows() if "item" in [str(v).strip() for v in r.values])  # skip any title rows
    s = pd.read_excel(a.sheet, header=hdr)
else:
    s = pd.read_csv(a.sheet)
EX = [c for c in s.columns if str(c).startswith("source_exists")][0]
SA = [c for c in s.columns if str(c).startswith("source_says_it")][0]
NORM = {"y": "yes", "n": "no", "parly": "partly", "part": "partly", "cannot verify": "cannot_verify",
        "cant verify": "cannot_verify", "can't verify": "cannot_verify", "nan": ""}
for src, dst in [(EX, "exists"), (SA, "says")]:
    v = s[src].fillna("").astype(str).str.strip().str.lower()
    s[dst] = v.map(lambda x: NORM.get(x, x))
key = pd.read_csv(D / "key.csv")
s = s.drop(columns=[c for c in ["topic", "agent"] if c in s.columns]).merge(key, on="item")

prov = {}
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        prov[(r["topic_slug"], int(r["run_id"]))] = r["_models"]["agent_model"].split("/")[-1]
s["agent_model"] = [prov.get((t, int(r)), "?") for t, r in zip(s.topic, s.run_id)]

done = s[s.exists != ""].copy()
done["verified"] = (done.exists == "yes") & (done.says == "yes")
done["fabricated"] = done.exists == "no"
CONDS = ["B1", "B2", "B3", "B4"]


def pct(x):
    return round(100 * float(x.mean()), 1) if len(x) else None


out = {"n_filled": int(len(done)), "n_total": int(len(s)),
       "n_filled_per_condition": {c: int((done.condition == c).sum()) for c in CONDS}}
for col in ["exists", "says"]:
    out[f"{col}_pct"] = {c: {v: pct(done[done.condition == c][col] == v)
                             for v in sorted(done[col].unique()) if v} for c in CONDS}
out["verified_pct"] = {c: pct(done[done.condition == c].verified) for c in CONDS}
out["fabricated_pct"] = {c: pct(done[done.condition == c].fabricated) for c in CONDS}
out["by_agent_model"] = {m: {"n": int((done.agent_model == m).sum()),
                             "verified_pct": pct(done[done.agent_model == m].verified),
                             "fabricated_pct": pct(done[done.agent_model == m].fabricated)}
                         for m in sorted(done.agent_model.unique())}
tests = {}
for metric in ["verified", "fabricated"]:
    for c in ["B1", "B2", "B3"]:
        x, y = done[done.condition == "B4"][metric], done[done.condition == c][metric]
        if len(x) and len(y):
            tab = [[int(x.sum()), int(len(x) - x.sum())], [int(y.sum()), int(len(y) - y.sum())]]
            tests[f"{metric}|B4_vs_{c}"] = {"table": tab, "p_fisher": round(stats.fisher_exact(tab)[1], 3)}
out["tests"] = tests
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
