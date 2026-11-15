"""
revision/scripts/eng_checks.py  (supervisor ch.6 item 6)
Engagement depth recomputed without check 2 ("moderator intervention used"), which can only
be passed when a moderator spoke. Score2 = 5 * mean(round_progressed, crux_identified_or_approached).
B1-B4: per-check re-score results/eng__meta-llama_Llama-3.3-70B-Instruct.jsonl
EXT:   runs/sweep_external_scores/round_scores.csv (same rubric, per-check stored)
Writes revision/results/eng_checks.json
"""
import ast, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
CK = ["round_progressed", "moderator_intervention_used", "crux_identified_or_approached"]
prov = {}
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        prov[(r["topic_slug"], f"run_{r['run_id']}")] = r["_models"]["agent_model"].split("/")[-1]

E = pd.DataFrame([json.loads(x) for x in open(ROOT / "revision/results/eng__meta-llama_Llama-3.3-70B-Instruct.jsonl")])
E = E[E.ok == True].drop_duplicates("key", keep="last")  # noqa: E712
E["agent_model"] = [prov.get((a, b), "?") for a, b in zip(E.topic_slug, E.run_id)]
for c in CK:
    E[c] = E.checks.apply(lambda x: bool(x.get(c)))
X = pd.read_csv(ROOT / "runs/sweep_external_scores/round_scores.csv")
X = X[X.condition == "BEXT"].copy()
X["checks"] = X.engagement_depth_round_checks.apply(ast.literal_eval)
for c in CK:
    X[c] = X.checks.apply(lambda x: bool(x.get(c)))
X["score"] = X.engagement_depth_round; X["condition"] = "EXT"; X["agent_model"] = "Llama-3.3-70B-Instruct"
cols = ["topic_slug", "run_id", "condition", "agent_model", "score"] + CK
D = pd.concat([E[cols], X[cols]], ignore_index=True)
D["score2"] = 5 * D[[CK[0], CK[2]]].mean(axis=1)
D["debate"] = D.topic_slug + "|" + D.run_id.astype(str)

def cliff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))

def mwu(a, b):
    return {"delta": round(cliff(a, b), 2), "p": round(float(stats.mannwhitneyu(a, b).pvalue), 3), "n": [len(a), len(b)]}

out = {}
for label, sub in [("all_agents", D[D.condition != "EXT"]), ("llama_agents", D[D.agent_model == "Llama-3.3-70B-Instruct"])]:
    deb = sub.groupby(["condition", "debate"])[["score", "score2"]].mean().reset_index()
    conds = sorted(deb.condition.unique())
    blk = {"n_rounds": {c: int((sub.condition == c).sum()) for c in conds},
           "check_pass_pct": {c: {k: round(100 * sub[sub.condition == c][k].mean(), 1) for k in CK} for c in conds},
           "score_3checks": {c: round(deb[deb.condition == c].score.mean(), 2) for c in conds},
           "score_checks_1_3": {c: round(deb[deb.condition == c].score2.mean(), 2) for c in conds}}
    pairs = [("B4", "B1"), ("B4", "B2"), ("B4", "B3"), ("B3", "B1")] + ([("EXT", "B4"), ("EXT", "B1")] if "EXT" in conds else [])
    for s in ["score", "score2"]:
        blk[f"tests_{s}"] = {f"{a}_vs_{b}": mwu(deb[deb.condition == a][s], deb[deb.condition == b][s]) for a, b in pairs}
    out[label] = blk
orig = pd.read_csv(ROOT / "eval_out/round_scores.csv")
orig["key"] = orig.topic_slug + "|" + orig.run_id.astype(str) + "|" + orig["round"].astype(str) + "|" + orig.agent
m = E.merge(orig[["key", "engagement_depth_round"]], on="key")
out["rescore_vs_original_spearman"] = round(float(stats.spearmanr(m.score, m.engagement_depth_round).statistic), 3)
json.dump(out, open(ROOT / "revision/results/eng_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
