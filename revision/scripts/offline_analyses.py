"""
revision/scripts/offline_analyses.py

Supervisor-feedback analyses that need NO model calls:
  A. agent-model split per condition, within-model comparisons, and condition
     effects controlled for agent model (stratified permutation test + OLS)
  B. moderator-model split in B3/B4 and its outcomes
  C. EXT vs Llama-only B4 debates
  D. power of the debate-level Mann-Whitney test at n = 15 per group
  E. anchoring check in both human studies (does human-judge agreement change
     as annotators see more judge scores?)
  F. hold-out check: judge agreement on the Study-1 turns that were NOT used in
     the model-selection benchmark

Output: revision/results/offline.json   (run from the project root with the venv)
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision" / "results"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)
BASE = ["B1", "B2", "B3", "B4"]
R = {}


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def mwu(a, b):
    if len(a) < 2 or len(b) < 2:
        return {"delta": None, "p": None, "n": [len(a), len(b)]}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"delta": r3(cliffs(a, b)), "p": r3(p), "n": [len(a), len(b)]}


# ---------------------------------------------------------------- provenance
runs = json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json"))
prov = {}
for blk in runs:
    for r in blk["runs"]:
        m = r["_models"]
        prov[(r["topic_slug"], f"run_{r['run_id']}")] = {
            "agent": m["agent_model"].split("/")[-1], "mod": (m.get("moderator_model") or "-").split("/")[-1],
            "rounds": m["rounds"]}

turn = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
turn = turn[turn.is_repair.astype(str).str.lower() != "true"].copy()
rnd = pd.read_csv(ROOT / "eval_out/round_scores.csv")
for df in (turn, rnd):
    df["agent_model"] = [prov[(a, b)]["agent"] for a, b in zip(df.topic_slug, df.run_id)]
    df["mod_model"] = [prov[(a, b)]["mod"] for a, b in zip(df.topic_slug, df.run_id)]
    df["debate"] = df.topic_slug + "|" + df.run_id.astype(str)
turn["has_fallacy"] = (turn.fallacy_count > 0).astype(float)

tdeb = turn.groupby(["condition", "debate", "topic_slug", "agent_model", "mod_model"])[
    ["argument_quality", "factual_grounding", "fallacy_count", "has_fallacy"]].mean().reset_index()
rdeb = rnd.groupby(["condition", "debate", "topic_slug", "agent_model", "mod_model"])[
    ["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]].mean().reset_index()
deb = tdeb.merge(rdeb, on=["condition", "debate", "topic_slug", "agent_model", "mod_model"])
METRICS = ["fallacy_count", "has_fallacy", "argument_quality", "factual_grounding",
           "factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]

# ---------------------------------------------------------------- A. agent model
R["A_split"] = {c: dict(Counter(deb[deb.condition == c].agent_model)) for c in BASE}
R["A_within_model_means"] = {
    m: {am: {c: r3(deb[(deb.condition == c) & (deb.agent_model == am)][m].mean()) for c in BASE}
         for am in sorted(deb.agent_model.unique())} for m in METRICS}
R["A_within_model_tests_B4_vs_B1"] = {
    m: {am: mwu(deb[(deb.condition == "B4") & (deb.agent_model == am)][m],
                deb[(deb.condition == "B1") & (deb.agent_model == am)][m]) for am in sorted(deb.agent_model.unique())}
    for m in METRICS}


def stratified_perm(df, metric, a, b, strata="agent_model", n=20000):
    """Difference in means a-b; labels permuted within strata (agent model)."""
    sub = df[df.condition.isin([a, b])].copy()
    obs = sub[sub.condition == a][metric].mean() - sub[sub.condition == b][metric].mean()
    groups = [g for _, g in sub.groupby(strata)]
    cnt = 0
    for _ in range(n):
        diffs = []
        lab_all, val_all = [], []
        for g in groups:
            lab = RNG.permutation(g.condition.values)
            lab_all.append(lab); val_all.append(g[metric].values)
        lab = np.concatenate(lab_all); val = np.concatenate(val_all)
        d = val[lab == a].mean() - val[lab == b].mean()
        cnt += abs(d) >= abs(obs) - 1e-12
    return {"diff": r3(obs), "p_stratified": r3((cnt + 1) / (n + 1))}


def ols_condition(df, metric):
    """metric ~ condition (B1 ref) + agent_model + topic, debate level; bootstrap CI for B4."""
    d = df.copy()
    X = np.column_stack([np.ones(len(d))] + [(d.condition == c).astype(float) for c in ["B2", "B3", "B4"]]
                        + [(d.agent_model == "gpt-oss-120b").astype(float)]
                        + [(d.topic_slug == t).astype(float) for t in ["climate_energy", "economy"]])
    y = d[metric].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    boots = []
    idx = np.arange(len(d))
    for _ in range(3000):
        s = RNG.choice(idx, len(idx))
        boots.append(np.linalg.lstsq(X[s], y[s], rcond=None)[0])
    boots = np.array(boots)
    names = ["const", "B2", "B3", "B4", "gptoss", "climate", "economy"]
    return {n: {"coef": r3(beta[i]), "ci": [r3(np.percentile(boots[:, i], 2.5)), r3(np.percentile(boots[:, i], 97.5))]}
            for i, n in enumerate(names)}


R["A_controlled"] = {m: {"perm_B4_vs_B1": stratified_perm(deb, m, "B4", "B1"),
                         "perm_B4_vs_B3": stratified_perm(deb, m, "B4", "B3"),
                         "perm_B3_vs_B1": stratified_perm(deb, m, "B3", "B1"),
                         "ols": ols_condition(deb, m)} for m in METRICS}

# ---------------------------------------------------------------- B. moderator model
R["B_mod_split"] = {c: dict(Counter(deb[deb.condition == c].mod_model)) for c in ["B3", "B4"]}
R["B_by_moderator"] = {c: {mm: {m: r3(deb[(deb.condition == c) & (deb.mod_model == mm)][m].mean()) for m in METRICS}
                           for mm in sorted(deb[deb.condition == c].mod_model.unique())} for c in ["B3", "B4"]}
R["B_tests_B4_llama_vs_alias"] = {m: mwu(deb[(deb.condition == "B4") & (deb.mod_model == "Llama-3.3-70B-Instruct")][m],
                                         deb[(deb.condition == "B4") & (deb.mod_model == "alias-huge-no-thinking")][m])
                                  for m in METRICS}

# ---------------------------------------------------------------- C. EXT vs Llama-only B4
et = pd.read_csv(ROOT / "runs/sweep_external_scores/turn_scores.csv")
et = et[et.is_repair.astype(str).str.lower() != "true"].copy()
et["has_fallacy"] = (et.fallacy_count > 0).astype(float)
er = pd.read_csv(ROOT / "runs/sweep_external_scores/round_scores.csv")
ext = et.groupby(["topic_slug", "run_id"])[["argument_quality", "factual_grounding", "fallacy_count", "has_fallacy"]].mean().join(
    er.groupby(["topic_slug", "run_id"])[["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]].mean())
ext["key"] = ext.index
b4l = deb[(deb.condition == "B4") & (deb.agent_model == "Llama-3.3-70B-Instruct")]
b1l = deb[(deb.condition == "B1") & (deb.agent_model == "Llama-3.3-70B-Instruct")]
R["C_ext_vs_B4_llama"] = {m: {"EXT": r3(ext[m].mean()), "B4_llama": r3(b4l[m].mean()), "B1_llama": r3(b1l[m].mean()),
                              "EXT_vs_B4_llama": mwu(ext[m], b4l[m])} for m in METRICS}

# ---------------------------------------------------------------- D. power
def power_mwu(delta, n=15, sims=4000, alpha=0.05):
    # shift of a normal giving Cliff's delta: delta = 2*Phi(d/sqrt2)-1  ->  d = sqrt2*Phi^-1((delta+1)/2)
    shift = np.sqrt(2) * stats.norm.ppf((abs(delta) + 1) / 2)
    hits = 0
    for _ in range(sims):
        a = RNG.normal(shift, 1, n); b = RNG.normal(0, 1, n)
        hits += stats.mannwhitneyu(a, b, alternative="two-sided").pvalue < alpha
    return hits / sims


R["D_power"] = {
    "n_per_group": 15,
    "power_at_delta": {str(d): round(power_mwu(d), 3) for d in [0.2, 0.3, 0.35, 0.43, 0.5, 0.54, 0.67]},
}
dets = [(d, power_mwu(d)) for d in np.arange(0.3, 0.75, 0.025)]
R["D_power"]["min_delta_for_80pct"] = r3(next((d for d, p in dets if p >= 0.8), None))
R["D_power"]["n_needed_for_delta_0.35_80pct"] = next(
    (n for n in range(15, 120, 5) if power_mwu(0.35, n=n, sims=2000) >= 0.8), None)

# ---------------------------------------------------------------- E. anchoring
HA = ROOT / ("human-annotations" if (ROOT / "human-annotations").is_dir() else "human-annotations-anon")
try:  # optional local name-spelling aliases (prefix -> canonical); not in the repository
    _AL = json.load(open(HA / "aliases.json"))
except (OSError, ValueError):
    _AL = {}
def _norm(n):
    k = str(n).replace(" ", "").lower()
    return next((c for pre, c in _AL.items() if k.startswith(pre)), n)
h1 = pd.read_csv(HA / "turn_annotations_rows.csv")
h1["ann"] = h1.annotator_name.map(_norm)
h1 = h1.sort_values(["ann", "timestamp"])
h1["pos"] = h1.groupby("ann").cumcount()
h1["n_ann"] = h1.groupby("ann").pos.transform("max") + 1
h1["half"] = np.where(h1.pos < h1.n_ann / 2, "first", "second")
E = {}
for dim in ["argument_quality", "factual_grounding"]:
    d = h1[pd.to_numeric(h1[f"h_{dim}"], errors="coerce").notna() & pd.to_numeric(h1[f"llm_{dim}"], errors="coerce").notna()].copy()
    d["h"] = pd.to_numeric(d[f"h_{dim}"]); d["l"] = pd.to_numeric(d[f"llm_{dim}"])
    d["ad"] = (d.h - d.l).abs(); d["w1"] = d.ad <= 1; d["ex"] = d.ad == 0
    rho = stats.spearmanr(d.pos, d.ad)
    E[dim] = {half: {"n": int((d.half == half).sum()), "within1": r3(100 * d[d.half == half].w1.mean()),
                     "exact": r3(100 * d[d.half == half].ex.mean()), "mae": r3(d[d.half == half].ad.mean()),
                     "bias": r3((d[d.half == half].l - d[d.half == half].h).mean())} for half in ["first", "second"]}
    E[dim]["spearman_position_vs_absdiff"] = {"rho": r3(rho.statistic), "p": r3(rho.pvalue)}
    E[dim]["mae_first_vs_second_mwu_p"] = r3(stats.mannwhitneyu(d[d.half == "first"].ad, d[d.half == "second"].ad).pvalue)
h2 = pd.read_csv(ROOT / "human-annotations/round_quality_annotations_rows.csv")
h2 = h2.sort_values(["annotator_name", "timestamp"])
h2["pos"] = h2.groupby("annotator_name").cumcount()
h2["n_ann"] = h2.groupby("annotator_name").pos.transform("max") + 1
h2["half"] = np.where(h2.pos < h2.n_ann / 2, "first", "second")
for dim in ["engagement_depth", "factual_consistency", "stance_integrity"]:
    d = h2.copy(); d["h"] = pd.to_numeric(d[f"h_{dim}"], errors="coerce"); d["l"] = pd.to_numeric(d[f"llm_{dim}"], errors="coerce")
    d = d.dropna(subset=["h", "l"]); d["ad"] = (d.h - d.l).abs()
    E[f"study2_{dim}"] = {half: {"n": int((d.half == half).sum()), "within1": r3(100 * (d[d.half == half].ad <= 1).mean()),
                                 "mae": r3(d[d.half == half].ad.mean())} for half in ["first", "second"]}
R["E_anchoring"] = E

# ---------------------------------------------------------------- F. hold-out
bench_keys = {(it["debate_id"], it["agent"]["turn_number"])
              for it in json.load(open(ROOT / "annotation/data/sample_transcript.json"))["items"] if it["type"] == "turn"}
h1["in_benchmark"] = [(a, b) in bench_keys for a, b in zip(h1.debate_id, h1.turn_number)]
F = {}
for dim in ["argument_quality", "factual_grounding"]:
    d = h1.copy(); d["h"] = pd.to_numeric(d[f"h_{dim}"], errors="coerce"); d["l"] = pd.to_numeric(d[f"llm_{dim}"], errors="coerce")
    d = d.dropna(subset=["h", "l"]); d["ad"] = (d.h - d.l).abs()
    F[dim] = {k: {"n_ratings": int(len(g)), "n_turns": int(g.groupby(["debate_id", "turn_number"]).ngroups),
                  "within1": r3(100 * (g.ad <= 1).mean()), "mae": r3(g.ad.mean())}
              for k, g in d.groupby(np.where(d.in_benchmark, "selection_turns", "holdout_turns"))}
R["F_holdout_stored_judge"] = F

json.dump(R, open(OUT / "offline.json", "w"), indent=1)
deb.to_csv(OUT / "debate_level_with_models.csv", index=False)
print(json.dumps(R, indent=1)[:6000])
