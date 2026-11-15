"""
revision/scripts/ch6_analyses.py  (supervisor's Chapter 6 comments)

S3  checkable content per turn by round: numeric figures and named sources per fresh turn,
    per condition and round, next to the B4 flag rate (does the flag rate fall because
    agents make fewer checkable claims?)
S7  moderator flags per party, split by flaw type, as a share of that party's fresh turns
    (B4: fallacy / argument-quality(unsupported, non-responsive) / factual-grounding(error);
     B3: factual errors)
S8  pooled turn means vs. means of debate means for every reported dimension
S1  50-repair hand-check sheet (moderator verdict hidden) + key file
Writes revision/results/ch6_analyses.json, revision/results/repair_handcheck/{sheet.xlsx,key.csv}
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json"))
OUT = {}
PARTIES = ["Republican", "Democratic", "Libertarian", "Green", "Constitution"]
NUM = re.compile(r"(?<![\w.])(?:\$\s?)?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|percent|billion|million|trillion|bn|tn))?")
YEAR = re.compile(r"^(19|20)\d{2}$")
SRC = re.compile(r"\b(?:CBO|GAO|EIA|BLS|IMF|NBER|IEA|IPCC|EPA|DHS|CRS|OECD|USDA|NOAA|NREL|FAIR|CIS|EPI|CAP|RAND|IRS|SSA|OMB|"
                 r"Treasury|Census|Cato|Heritage|Brookings|Pew|Urban Institute|Tax Foundation|Tax Policy Center|Federal Reserve|"
                 r"World Bank|Peterson|Penn Wharton|Kaiser|KFF|Manhattan Institute|American Immigration Council|Migration Policy|"
                 r"Congressional Budget Office|Government Accountability Office|Energy Information Administration|"
                 r"Bureau of Labor Statistics|Social Security Administration|Congressional Research Service|"
                 r"Center for (?:American Progress|Immigration Studies)|National Bureau of Economic Research|"
                 r"[Pp]latform|Article [IVX]+|Amendment)\b")


def nums(text):
    return sum(1 for m in NUM.finditer(text) if not YEAR.match(m.group(0).strip()))


def srcs(text):
    return len(SRC.findall(text))


rows = []
for blk in B:
    for r in blk["runs"]:
        c = f"B{r['baseline']}"
        turns = [(rd["round_number"], t) for rd in r["rounds"] for t in rd["turns"]]
        for i, (rn, t) in enumerate(turns):
            if t["agent_name"] not in PARTIES or t.get("is_repair"):
                continue
            d = t.get("diagnosis") or {}
            fl = lambda k: str(d.get(k)) == "True"  # noqa: E731
            rows.append({"condition": c, "debate": f"{r['topic_slug']}_{r['run_id']}", "round": rn, "agent": t["agent_name"],
                         "model": r["_models"]["agent_model"].split("/")[-1],
                         "numbers": nums(t["content"]), "sources": srcs(t["content"]),
                         "words": len(t["content"].split()),
                         "diag": bool(d), "f_fallacy": fl("fallacy_detected"), "f_aq": fl("argument_quality_detected"),
                         "f_fg": fl("factual_grounding_detected"),
                         "b3_factual": fl("factual_error_detected")})
T = pd.DataFrame(rows)
T["any_flag"] = T.f_fallacy | T.f_aq | T.f_fg
T["round_g"] = T["round"].clip(upper=4).map({1: "1", 2: "2", 3: "3", 4: "4+"})

# ---- S3
S3 = {}
for c in ["B1", "B2", "B3", "B4"]:
    g = T[T.condition == c].groupby("round_g")
    S3[c] = {rg: {"n_turns": int(len(x)), "numbers_per_turn": round(x.numbers.mean(), 2), "sources_per_turn": round(x.sources.mean(), 2),
                  "words": round(x.words.mean(), 1)} for rg, x in g}
b4 = T[(T.condition == "B4") & T.diag]
S3["B4_flag_rate_by_round_pct"] = {rg: round(100 * x.any_flag.mean(), 1) for rg, x in b4.groupby("round_g")}
S3["B4_flags_per_checkable_item"] = {rg: round(x.any_flag.sum() / max(1, (x.numbers + x.sources).sum()), 3) for rg, x in b4.groupby("round_g")}
# within-B4 logistic-ish check: does flag rate still fall with round when numbers/sources are held fixed?
import statsmodels.formula.api as smf  # noqa: E402

d = b4.assign(flag=b4.any_flag.astype(int), r1=(b4["round"] == 1).astype(int))
fit = smf.logit("flag ~ r1 + numbers + sources + words", d).fit(disp=0)
S3["B4_logit_flag"] = {k: {"coef": round(float(fit.params[k]), 3), "p": round(float(fit.pvalues[k]), 4)} for k in fit.params.index}
OUT["S3_checkable_content_by_round"] = S3

# ---- S7
S7 = {"B4_flags_per_fresh_turn_pct": {}, "B3_factual_flags_per_fresh_turn_pct": {}, "B4_counts": {}}
for p in PARTIES:
    x = T[(T.condition == "B4") & (T.agent == p) & T.diag]
    S7["B4_flags_per_fresh_turn_pct"][p] = {"turns": int(len(x)), "any": round(100 * x.any_flag.mean(), 1),
                                            "fallacy": round(100 * x.f_fallacy.mean(), 1),
                                            "unsupported_or_nonresponsive": round(100 * x.f_aq.mean(), 1),
                                            "factual_error": round(100 * x.f_fg.mean(), 1)}
    S7["B4_counts"][p] = {"any": int(x.any_flag.sum()), "fallacy": int(x.f_fallacy.sum()), "aq": int(x.f_aq.sum()), "fg": int(x.f_fg.sum())}
    y = T[(T.condition == "B3") & (T.agent == p)]
    S7["B3_factual_flags_per_fresh_turn_pct"][p] = {"turns": int(len(y)), "factual_error": round(100 * y.b3_factual.mean(), 1),
                                                    "count": int(y.b3_factual.sum())}
# moderator-model split for B4 flags by party
mm = {}
for blk in B:
    for r in blk["runs"]:
        mm[f"{r['topic_slug']}_{r['run_id']}"] = str(r["_models"].get("moderator_model") or "none").split("/")[-1]
T["mod_model"] = T.debate.map(mm)
S7["B4_any_flag_by_party_and_moderator_pct"] = {m: {p: round(100 * T[(T.condition == "B4") & T.diag & (T.agent == p) & (T.mod_model == m)].any_flag.mean(), 1)
                                                    for p in PARTIES} for m in sorted(T[T.condition == "B4"].mod_model.unique())}
OUT["S7_flags_by_party"] = S7

# ---- S8 pooled vs debate-level
ts = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
ts = ts[~ts.is_repair.astype(bool)]
ts["debate"] = ts.topic_slug + "_" + ts.run_id
ts["has_fallacy"] = (ts.fallacy_count > 0).astype(float)
rs = pd.read_csv(ROOT / "eval_out/round_scores.csv")
rs["debate"] = rs.topic_slug + "_" + rs.run_id
S8 = {}
for df, cols in [(ts, ["argument_quality", "factual_grounding", "fallacy_count", "has_fallacy"]),
                 (rs, ["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"])]:
    for col in cols:
        S8[col] = {c: {"pooled": round(df[df.condition == c][col].mean(), 3),
                       "debate_level": round(df[df.condition == c].groupby("debate")[col].mean().mean(), 3)} for c in ["B1", "B2", "B3", "B4"]}
OUT["S8_pooled_vs_debate"] = S8

# ---- S1 hand-check sheet
reps = []
for blk in B:
    for r in blk["runs"]:
        if r["baseline"] != 4:
            continue
        turns = [t for rd in r["rounds"] for t in rd["turns"]]
        for i, t in enumerate(turns):
            if not t.get("is_repair"):
                continue
            crit = next((x for x in reversed(turns[:i]) if x["agent_name"] == "Moderator"), None)
            orig = next((x for x in reversed(turns[:i]) if x["agent_name"] == t["agent_name"] and not x.get("is_repair")), None)
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            rejected = bool(nxt and nxt["agent_name"] == "Moderator" and nxt.get("mod_scope") == "turn")
            unresolved = bool(rejected and "unresolved" in str(nxt.get("mod_label", "")).lower())
            reps.append({"debate": f"{r['topic_slug']}_{r['run_id']}", "topic": r["topic_slug"], "turn": t["turn_number"],
                         "agent": t["agent_name"], "agent_model": r["_models"]["agent_model"].split("/")[-1],
                         "flagged_turn": orig["content"] if orig else "", "moderator_critique": crit["content"] if crit else "",
                         "repair": t["content"],
                         "moderator_verdict": "unresolved" if unresolved else ("second_attempt" if rejected else "accepted")})
R = pd.DataFrame(reps)
OUT["S1_repairs"] = {"repair_turns": int(len(R)), "moderator_verdict_counts": R.moderator_verdict.value_counts().to_dict()}
samp = R.sample(50, random_state=11).reset_index(drop=True)
samp.insert(0, "item", [f"R{i + 1:02d}" for i in range(len(samp))])
D = ROOT / "revision/results/repair_handcheck"
D.mkdir(parents=True, exist_ok=True)
sheet = samp[["item", "topic", "agent", "flagged_turn", "moderator_critique", "repair"]].copy()
sheet["flaw_fixed (yes/partly/no)"] = ""
sheet["new_problem_introduced (yes/no)"] = ""
sheet["notes"] = ""
sheet.to_excel(D / "sheet.xlsx", index=False)
samp[["item", "debate", "turn", "agent", "agent_model", "moderator_verdict"]].to_csv(D / "key.csv", index=False)
OUT["S1_repairs"]["sample_verdicts"] = samp.moderator_verdict.value_counts().to_dict()

json.dump(OUT, open(ROOT / "revision/results/ch6_analyses.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
