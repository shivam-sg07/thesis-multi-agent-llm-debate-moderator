"""
revision/scripts/analyze_blind.py

Analyses the BLIND cross-condition human study (run after annotators finish).
Reads the turn ratings from the study DB (or a CSV export), joins them with
blind_study/key.csv, and reports:
  - human scores per condition (B1-B4) and B4 vs B1 / B4 vs B3 tests
  - human-judge agreement (MAE, within-1, Spearman) overall and per condition
  - judge minus human bias per condition (does the judge favour B4 more than humans do?)
  - inter-annotator agreement (Krippendorff's alpha, interval)
Writes revision/results/blind_study/blind_results.json

  venv/bin/python revision/scripts/analyze_blind.py [--db revision/results/blind_study/blind.db | --csv export.csv]
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "revision/results/blind_study"
ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(D / "blind.db"))
ap.add_argument("--csv", default=str(D / "csv/turn_annotations.csv") if (D / "csv/turn_annotations.csv").exists() else "")
ap.add_argument("--out", default=str(D / "blind_results.json"))
a = ap.parse_args()

if a.csv:
    h = pd.read_csv(a.csv)
elif Path(a.db).exists() and Path(a.db).stat().st_size > 0:
    h = pd.read_sql("select * from turn_annotations", sqlite3.connect(a.db))
else:
    raise SystemExit("No ratings yet: revision/results/blind_study/csv/turn_annotations.csv does not exist.\n"
                     "Start the study with revision/run_blind_study.sh, let the annotators rate, then run this again.")
if h.empty:
    raise SystemExit("The ratings file is empty: no turn has been rated yet.")
key = pd.read_csv(D / "key.csv")
h = h.drop(columns=[c for c in key.columns if c in h.columns])  # judge scores come from key.csv
h = h.merge(key, left_on="debate_id", right_on="item")
h = h.sort_values("timestamp").drop_duplicates(["annotator_name", "item"], keep="last")
for c in ["h_argument_quality", "h_factual_grounding"]:
    h[c] = pd.to_numeric(h[c], errors="coerce")
h["h_fallacy"] = h.h_fallacy.fillna("none").astype(str).str.strip().str.lower()
NO_FALLACY = ["none", "", "no", "nan"]
# "not_sure" is not a fallacy judgement -> missing (sensitivity check below counts it as "none")
h["h_has_fallacy"] = np.where(h.h_fallacy == "not_sure", np.nan, (~h.h_fallacy.isin(NO_FALLACY)).astype(float))
h["llm_has_fallacy"] = (h.llm_fallacy_count > 0).astype(float)
CONDS = ["B1", "B2", "B3", "B4"]
MET = {"argument_quality": ("h_argument_quality", "llm_argument_quality"),
       "factual_grounding": ("h_factual_grounding", "llm_factual_grounding"),
       "has_fallacy": ("h_has_fallacy", "llm_has_fallacy")}


def r3(x):
    return None if x is None or pd.isna(x) else round(float(x), 3)


def mwu(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return None
    d = ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))
    return {"delta": r3(d), "p": r3(stats.mannwhitneyu(x, y).pvalue), "n": [len(x), len(y)]}


def alpha_interval(df, col):
    """Krippendorff's alpha (interval) from a long table of (annotator, item, value)."""
    m = df.pivot_table(index="item", columns="annotator_name", values=col)
    vals = [r.dropna().values for _, r in m.iterrows()]
    vals = [v for v in vals if len(v) >= 2]
    if not vals:
        return None
    allv = np.concatenate(vals)
    n = len(allv)
    do = sum(((v[:, None] - v[None, :]) ** 2).sum() / (len(v) - 1) for v in vals) / n
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return r3(1 - do / de) if de > 0 else None


out = {"n_annotators": int(h.annotator_name.nunique()), "n_ratings": len(h), "items_rated": int(h.item.nunique())}
item = h.groupby(["item", "condition", "agent_model"])[[v[0] for v in MET.values()] + [v[1] for v in MET.values()]].mean().reset_index()
for m, (hc, lc) in MET.items():
    blk = {"human_mean": {c: r3(item[item.condition == c][hc].mean()) for c in CONDS},
           "judge_mean": {c: r3(item[item.condition == c][lc].mean()) for c in CONDS},
           "judge_minus_human": {c: r3((item[item.condition == c][lc] - item[item.condition == c][hc]).mean()) for c in CONDS},
           "human_tests": {f"{x}_vs_{y}": mwu(item[item.condition == x][hc], item[item.condition == y][hc])
                           for x, y in [("B4", "B1"), ("B4", "B3"), ("B3", "B1"), ("B4", "B2")]},
           "agreement_rating_level": {"mae": r3((h[lc] - h[hc]).abs().mean()), "within1": r3(100 * ((h[lc] - h[hc]).abs() <= 1).mean()),
                                      "spearman": r3(stats.spearmanr(h[lc], h[hc], nan_policy="omit").statistic)},
           "agreement_by_condition_mae": {c: r3((h[h.condition == c][lc] - h[h.condition == c][hc]).abs().mean()) for c in CONDS},
           "krippendorff_alpha_humans": alpha_interval(h, hc),
           "krippendorff_alpha_with_judge": alpha_interval(pd.concat([
               h[["item", "annotator_name", hc]],
               h.drop_duplicates("item")[["item", lc]].rename(columns={lc: hc}).assign(annotator_name="JUDGE")]), hc)}
    out[m] = blk
# does the judge's condition ranking match humans'? (bias difference B4 vs B1)
out["judge_inflation_B4_minus_B1"] = {m: r3((out[m]["judge_minus_human"]["B4"] or 0) - (out[m]["judge_minus_human"]["B1"] or 0)) for m in MET}

# ---- extra checks -------------------------------------------------------------
X = {}
X["fallacy_not_sure_ratings"] = int((h.h_fallacy == "not_sure").sum())
ns = h.assign(f=(~h.h_fallacy.isin(NO_FALLACY + ["not_sure"])).astype(float))
X["has_fallacy_human_mean_not_sure_as_none"] = {c: r3(ns[ns.condition == c].groupby("item").f.mean().mean()) for c in CONDS}
# item-level: majority of annotators vs judge (does the judge flag the same turns as most humans?)
tr = json.load(open(D / "blind_transcript.json"))["items"]
jtype = {i["debate_id"]: str(i["agent"]["llm_scores"].get("fallacy") or "none").lower() for i in tr}
maj = h.dropna(subset=["h_has_fallacy"]).groupby("item").agg(
    hm=("h_has_fallacy", "mean"), judge=("llm_has_fallacy", "first"), condition=("condition", "first"))
maj["human_majority"] = (maj.hm > 0.5).astype(int)
a_ = (maj.human_majority == maj.judge).mean()
pe = maj.human_majority.mean() * maj.judge.mean() + (1 - maj.human_majority.mean()) * (1 - maj.judge.mean())
X["fallacy_majority_vs_judge"] = {
    "items": int(len(maj)), "agreement_pct": r3(100 * a_), "cohen_kappa": r3((a_ - pe) / (1 - pe)) if pe < 1 else None,
    "both_flag": int(((maj.human_majority == 1) & (maj.judge == 1)).sum()),
    "only_judge_flags": int(((maj.human_majority == 0) & (maj.judge == 1)).sum()),
    "only_humans_flag": int(((maj.human_majority == 1) & (maj.judge == 0)).sum()),
    "neither": int(((maj.human_majority == 0) & (maj.judge == 0)).sum()),
    "human_majority_flag_rate_by_condition": {c: r3(maj[maj.condition == c].human_majority.mean()) for c in CONDS}}
# fallacy type: when an annotator and the judge both flag a turn, do they name the same fallacy?
both = h[(h.h_has_fallacy == 1) & (h.llm_has_fallacy == 1)].copy()
both["jt"] = both.item.map(jtype)
X["fallacy_type_match_when_both_flag"] = {"ratings": int(len(both)),
                                          "same_type_pct": r3(100 * (both.h_fallacy == both.jt).mean()) if len(both) else None}
# unsupported claim (human-only question; the judge has no matching score)
h["h_unsup"] = h.h_unsupported_claim.astype(str).str.lower().map({"yes": 1.0, "no": 0.0})
X["unsupported_claim_pct"] = {c: r3(100 * h[h.condition == c].h_unsup.mean()) for c in CONDS}
X["unsupported_claim_by_annotator_pct"] = {k: r3(100 * v) for k, v in h.groupby("annotator_name").h_unsup.mean().items()}
X["unsupported_claim_alpha"] = alpha_interval(h, "h_unsup")  # interval alpha on 0/1 == nominal alpha
X["unsupported_claim_tests"] = {f"B4_vs_{c}": mwu(h[h.condition == "B4"].groupby("item").h_unsup.mean(),
                                                  h[h.condition == c].groupby("item").h_unsup.mean()) for c in ["B1", "B2", "B3"]}
# rating spread: why alpha is low on the 1-5 scales (most ratings are 4 or 5)
X["rating_distribution"] = {c: {int(k): int(v) for k, v in h[c].value_counts().sort_index().items()}
                            for c in ["h_argument_quality", "h_factual_grounding"]}
X["annotator_means"] = {k: {m: r3(v) for m, v in g[["h_argument_quality", "h_factual_grounding", "h_has_fallacy"]].mean().items()}
                        for k, g in h.groupby("annotator_name")}
out["extra"] = X
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
