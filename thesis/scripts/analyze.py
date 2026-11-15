"""
thesis/scripts/analyze.py

Recomputes every statistic reported in the thesis from the raw evaluation files,
so that each number in the text can be traced back to a file on disk.

Inputs (all relative to the project root):
  eval_out/turn_scores.csv, round_scores.csv, topic_scores.csv   60-debate RQ1 set
  eval_out/rescore_argq.csv, rescore_topic.csv                   de-saturated re-score (n=36)
  runs/batch_mixed_20261002_112010.json                          60-debate transcripts
  runs/sweep_external.json + runs/sweep_external_scores/*.csv    external baseline (n=15)
  human-annotations/*.json                                       RQ3 validation summaries

Output:
  thesis/data/stats.json   every number used in the text and tables

Run from the project root with the project venv (needs sentence-transformers):
  venv/bin/python thesis/scripts/analyze.py
"""
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
# raw annotation exports stay local; the public repository ships anonymised copies
HA = ROOT / ("human-annotations" if (ROOT / "human-annotations").is_dir() else "human-annotations-anon")
OUT = ROOT / "thesis" / "data"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261022)
BASELINES = ["B1", "B2", "B3", "B4"]
TOPICS = {"immigration": "Immigration", "climate_energy": "Climate", "economy": "Economy"}


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def mwu(a, b):
    """Two-sided Mann-Whitney U on debate-level values + Cliff's delta (a vs b)."""
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(u), "p": float(p), "delta": float(cliffs_delta(a, b))}


def boot_ci(values, n=10000):
    values = np.asarray(values)
    means = RNG.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


S = {}

# ---------------------------------------------------------------------------
# Turn level (fresh turns only for the baseline comparison)
# ---------------------------------------------------------------------------
turn = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
turn["is_repair"] = turn["is_repair"].astype(str).str.lower() == "true"
turn["debate"] = turn["topic_slug"] + "|" + turn["run_id"].astype(str)
turn["has_fallacy"] = (turn["fallacy_count"] > 0).astype(int)
fresh = turn[~turn["is_repair"]].copy()

S["n_turns_scored"] = int(len(turn))
S["n_fresh"] = {b: int((fresh.condition == b).sum()) for b in BASELINES}
S["n_repair"] = int(turn["is_repair"].sum())

turn_metrics = ["argument_quality", "factual_grounding", "fallacy_count", "has_fallacy"]
pooled = fresh.groupby("condition")[turn_metrics].mean()
S["turn_pooled"] = {b: {m: r2(pooled.loc[b, m]) for m in turn_metrics} for b in BASELINES}

deb = fresh.groupby(["condition", "topic_slug", "debate"])[turn_metrics].mean().reset_index()
S["turn_debate_level"] = {}
for m in turn_metrics:
    S["turn_debate_level"][m] = {}
    for b in BASELINES:
        v = deb[deb.condition == b][m].values
        S["turn_debate_level"][m][b] = {"mean": r2(v.mean()), "sd": r2(v.std(ddof=1)), "ci": [r2(x) for x in boot_ci(v)], "n": int(len(v))}

# pairwise tests (debate level, n=15 per baseline)
def pairwise(df, metrics):
    out = {}
    for m in metrics:
        out[m] = {}
        groups = {b: df[df.condition == b][m].values for b in BASELINES}
        kw = stats.kruskal(*groups.values())
        out[m]["kruskal"] = {"H": r2(kw.statistic), "p": r2(kw.pvalue)}
        for a, b in [("B4", "B1"), ("B4", "B2"), ("B4", "B3"), ("B2", "B1"), ("B3", "B1")]:
            t = mwu(groups[a], groups[b])
            out[m][f"{a}_vs_{b}"] = {k: r2(v) for k, v in t.items()}
    return out

S["turn_tests"] = pairwise(deb, turn_metrics)

# per topic
S["turn_by_topic"] = {}
for m in ["argument_quality", "factual_grounding", "fallacy_count"]:
    S["turn_by_topic"][m] = {
        TOPICS[t]: {b: r2(fresh[(fresh.topic_slug == t) & (fresh.condition == b)][m].mean()) for b in BASELINES}
        for t in TOPICS
    }

# fallacy types
ft = Counter()
ft_by_b = {b: Counter() for b in BASELINES}
for _, row in fresh.iterrows():
    if isinstance(row["fallacy_types"], str) and row["fallacy_types"].strip():
        for f in row["fallacy_types"].split(","):
            f = f.strip()
            if f:
                ft[f] += 1
                ft_by_b[row["condition"]][f] += 1
S["fallacy_types"] = dict(ft)
S["fallacy_types_by_baseline"] = {b: dict(ft_by_b[b]) for b in BASELINES}
S["fallacy_total_by_baseline"] = {b: int(fresh[fresh.condition == b].fallacy_count.sum()) for b in BASELINES}

# round trajectory (fresh turns), per baseline
S["turn_by_round"] = {}
for b in BASELINES:
    sub = fresh[fresh.condition == b].groupby("round")[["argument_quality", "factual_grounding", "fallacy_count"]].agg(["mean", "count"])
    S["turn_by_round"][b] = {
        int(r): {
            "argument_quality": r2(sub.loc[r, ("argument_quality", "mean")]),
            "factual_grounding": r2(sub.loc[r, ("factual_grounding", "mean")]),
            "fallacy_count": r2(sub.loc[r, ("fallacy_count", "mean")]),
            "n": int(sub.loc[r, ("argument_quality", "count")]),
        }
        for r in sub.index
    }

# within-debate trend: Spearman of round vs fallacy count (fresh turns), per baseline
S["round_trend_spearman"] = {}
for b in BASELINES:
    sub = fresh[fresh.condition == b]
    rho_aq = stats.spearmanr(sub["round"], sub["argument_quality"])
    rho_f = stats.spearmanr(sub["round"], sub["fallacy_count"])
    S["round_trend_spearman"][b] = {
        "aq_rho": r2(rho_aq.statistic), "aq_p": r2(rho_aq.pvalue),
        "fallacy_rho": r2(rho_f.statistic), "fallacy_p": r2(rho_f.pvalue),
    }

# repair vs fresh (B4)
b4 = turn[turn.condition == "B4"]
S["repair_vs_fresh"] = {
    k: {m: r2(b4[b4.is_repair == v][m].mean()) for m in ["argument_quality", "factual_grounding", "fallacy_count"]}
    for k, v in [("fresh", False), ("repair", True)]
}

# party profiles (fresh, all baselines and B4 only)
S["party_profiles"] = {}
for scope, df in [("all", fresh), ("B4", fresh[fresh.condition == "B4"]), ("B1", fresh[fresh.condition == "B1"])]:
    g = df.groupby("agent")[["argument_quality", "factual_grounding", "fallacy_count"]].mean()
    S["party_profiles"][scope] = {a: {m: r2(g.loc[a, m]) for m in g.columns} for a in g.index}

# ---------------------------------------------------------------------------
# Round and topic level
# ---------------------------------------------------------------------------
rnd = pd.read_csv(ROOT / "eval_out/round_scores.csv")
rnd["debate"] = rnd["topic_slug"] + "|" + rnd["run_id"].astype(str)
round_metrics = ["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]
S["n_round_rows"] = int(len(rnd))
S["round_pooled"] = {b: {m: r2(rnd[rnd.condition == b][m].mean()) for m in round_metrics} for b in BASELINES}
rdeb = rnd.groupby(["condition", "topic_slug", "debate"])[round_metrics].mean().reset_index()
S["round_debate_level"] = {
    m: {b: {"mean": r2(rdeb[rdeb.condition == b][m].mean()), "ci": [r2(x) for x in boot_ci(rdeb[rdeb.condition == b][m].values)]} for b in BASELINES}
    for m in round_metrics
}
S["round_tests"] = pairwise(rdeb, round_metrics)
S["round_by_topic"] = {
    m: {TOPICS[t]: {b: r2(rnd[(rnd.topic_slug == t) & (rnd.condition == b)][m].mean()) for b in BASELINES} for t in TOPICS}
    for m in round_metrics
}
S["round_by_round_B4"] = {
    int(r): {m: r2(rnd[(rnd.condition == "B4") & (rnd["round"] == r)][m].mean()) for m in round_metrics}
    for r in sorted(rnd["round"].unique())
}

top = pd.read_csv(ROOT / "eval_out/topic_scores.csv")
top["debate"] = top["topic_slug"] + "|" + top["run_id"].astype(str)
topic_metrics = ["overall_coherence_topic", "position_drift_topic"]
S["n_topic_rows"] = int(len(top))
S["topic_pooled"] = {b: {m: r2(top[top.condition == b][m].mean()) for m in topic_metrics} for b in BASELINES}
tdeb = top.groupby(["condition", "debate"])[topic_metrics].mean().reset_index()
S["topic_tests"] = pairwise(tdeb, topic_metrics)
S["topic_share_max"] = {b: {m: r2((top[top.condition == b][m] == 5.0).mean()) for m in topic_metrics} for b in BASELINES}

# ---------------------------------------------------------------------------
# De-saturated re-score (n = 36 debates, 9 per baseline)
# ---------------------------------------------------------------------------
ra = pd.read_csv(ROOT / "eval_out/rescore_argq.csv")
ra["debate"] = ra["topic_slug"] + "|" + ra["run_id"].astype(str)
radeb = ra.groupby(["condition", "debate"])["argument_quality"].mean().reset_index()
S["rescore_argq"] = {
    "n_turns": int(len(ra)),
    "n_debates": {b: int((radeb.condition == b).sum()) for b in BASELINES},
    "pooled": {b: r2(ra[ra.condition == b]["argument_quality"].mean()) for b in BASELINES},
    "debate": {b: r2(radeb[radeb.condition == b]["argument_quality"].mean()) for b in BASELINES},
    "ci": {b: [r2(x) for x in boot_ci(radeb[radeb.condition == b]["argument_quality"].values)] for b in BASELINES},
    "B4_vs_B1": {k: r2(v) for k, v in mwu(radeb[radeb.condition == "B4"]["argument_quality"], radeb[radeb.condition == "B1"]["argument_quality"]).items()},
    "B4_vs_B2": {k: r2(v) for k, v in mwu(radeb[radeb.condition == "B4"]["argument_quality"], radeb[radeb.condition == "B2"]["argument_quality"]).items()},
    "B4_vs_B3": {k: r2(v) for k, v in mwu(radeb[radeb.condition == "B4"]["argument_quality"], radeb[radeb.condition == "B3"]["argument_quality"]).items()},
}
rt = pd.read_csv(ROOT / "eval_out/rescore_topic.csv")
S["rescore_topic"] = {
    "n_rows": int(len(rt)),
    "pooled": {b: {m: r2(rt[rt.condition == b][m].mean()) for m in topic_metrics} for b in BASELINES},
}

# ---------------------------------------------------------------------------
# Transcripts: corpus size, interventions, repair actions, resolution outcomes
# ---------------------------------------------------------------------------
runs = json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json"))
corpus = defaultdict(lambda: Counter())
interv_type = {b: Counter() for b in BASELINES}
interv_round_b4 = Counter()
interv_target_b4 = Counter()
repair_actions = Counter()
repair_by_round = defaultdict(Counter)
models = Counter()
mod_models = Counter()
rounds_planned = Counter()
words = {b: [] for b in BASELINES}
flagged_turns_by_round_b4 = defaultdict(lambda: [0, 0])  # round -> [flagged fresh, fresh]
unresolved_b4 = 0
round_end_reason = Counter()
for blk in runs:
    for r in blk["runs"]:
        b = f"B{r['baseline']}"
        m = r.get("_models", {})
        models[m.get("agent_model")] += 1
        if m.get("moderator_model"):
            mod_models[m.get("moderator_model")] += 1
        rounds_planned[m.get("rounds")] += 1
        corpus[b]["debates"] += 1
        corpus[b]["rounds"] += r["num_rounds"]
        for rd in r["rounds"]:
            for t in rd["turns"]:
                corpus[b]["turns"] += 1
                if t["agent_name"].lower() == "moderator":
                    corpus[b]["moderator_turns"] += 1
                    continue
                if t.get("is_repair"):
                    corpus[b]["repair_turns"] += 1
                    txt = t["content"]
                    hit = re.search(r"\b(DEFEND|REVISE|RETRACT)\b", txt)
                    act = hit.group(1) if hit else "UNCLASSIFIED"
                    repair_actions[act] += 1
                    repair_by_round[rd["round_number"]][act] += 1
                else:
                    corpus[b]["fresh_turns"] += 1
                    words[b].append(len(t["content"].split()))
                    if b == "B4":
                        dg = t.get("diagnosis") or {}
                        flagged = bool(dg.get("fallacy_detected") or dg.get("argument_quality_detected") or dg.get("factual_grounding_detected"))
                        flagged_turns_by_round_b4[rd["round_number"]][0] += int(flagged)
                        flagged_turns_by_round_b4[rd["round_number"]][1] += 1
        for iv in r.get("moderator_interventions", []):
            tt = iv.get("trigger_types") or [iv.get("type")]
            for x in tt:
                interv_type[b][x] += 1
            if b == "B4":
                interv_round_b4[iv.get("round")] += 1
                interv_target_b4[iv.get("target_agent")] += 1
                if "unresolved" in tt:
                    unresolved_b4 += 1
                if "stagnation" in tt:
                    round_end_reason["stagnation"] += 1
                if "tmax" in tt:
                    round_end_reason["tmax"] += 1
                if "final_summary" in tt:
                    round_end_reason["final_summary"] += 1

S["corpus"] = {b: dict(corpus[b]) for b in BASELINES}
S["corpus_total"] = {k: int(sum(corpus[b][k] for b in BASELINES)) for k in ["debates", "rounds", "turns", "moderator_turns", "repair_turns", "fresh_turns"]}
S["mean_words_fresh"] = {b: r2(np.mean(words[b])) for b in BASELINES}
S["agent_models"] = dict(models)
S["moderator_models"] = dict(mod_models)
S["rounds_planned"] = {str(k): v for k, v in rounds_planned.items()}
S["interventions_by_type"] = {b: dict(interv_type[b]) for b in BASELINES}
S["interventions_total"] = {b: int(sum(interv_type[b].values())) for b in BASELINES}
S["interventions_by_round_B4"] = {str(k): v for k, v in sorted(interv_round_b4.items())}
S["interventions_by_target_B4"] = dict(interv_target_b4)
S["repair_actions"] = dict(repair_actions)
S["repair_actions_by_round"] = {str(k): dict(v) for k, v in sorted(repair_by_round.items())}
S["flag_rate_by_round_B4"] = {str(k): {"flagged": v[0], "fresh": v[1], "rate": r2(v[0] / v[1])} for k, v in sorted(flagged_turns_by_round_b4.items())}
S["round_end_reason_B4"] = dict(round_end_reason)

# ---------------------------------------------------------------------------
# External baseline (Tsirmpas et al. facilitator), n = 15
# ---------------------------------------------------------------------------
ext_t = pd.read_csv(ROOT / "runs/sweep_external_scores/turn_scores.csv")
ext_t["is_repair"] = ext_t["is_repair"].astype(str).str.lower() == "true"
ext_t = ext_t[~ext_t.is_repair]
ext_t["debate"] = ext_t["topic_slug"] + "|" + ext_t["run_id"].astype(str)
ext_r = pd.read_csv(ROOT / "runs/sweep_external_scores/round_scores.csv")
ext_r["debate"] = ext_r["topic_slug"] + "|" + ext_r["run_id"].astype(str)
ext_tp = pd.read_csv(ROOT / "runs/sweep_external_scores/topic_scores.csv")
edeb = ext_t.groupby("debate")[["argument_quality", "factual_grounding", "fallacy_count"]].mean()
erdeb = ext_r.groupby("debate")[round_metrics].mean()
b4deb = deb[deb.condition == "B4"].set_index("debate")
b1deb = deb[deb.condition == "B1"].set_index("debate")
b4rdeb = rdeb[rdeb.condition == "B4"].set_index("debate")
S["external"] = {"n_debates": int(len(edeb)), "n_fresh_turns": int(len(ext_t)), "metrics": {}}
for m in ["argument_quality", "factual_grounding", "fallacy_count"]:
    S["external"]["metrics"][m] = {
        "EXT": r2(edeb[m].mean()), "B4": r2(b4deb[m].mean()), "B1": r2(b1deb[m].mean()),
        "EXT_vs_B4": {k: r2(v) for k, v in mwu(edeb[m], b4deb[m]).items()},
    }
for m in round_metrics:
    S["external"]["metrics"][m] = {
        "EXT": r2(erdeb[m].mean()), "B4": r2(b4rdeb[m].mean()),
        "B1": r2(rdeb[rdeb.condition == "B1"][m].mean()),
        "EXT_vs_B4": {k: r2(v) for k, v in mwu(erdeb[m], b4rdeb[m]).items()},
    }
for m in topic_metrics:
    S["external"]["metrics"][m] = {"EXT": r2(ext_tp[m].mean()), "B4": r2(top[top.condition == "B4"][m].mean())}
ext_runs = json.load(open(ROOT / "runs/sweep_external.json"))
ef_turns = ef_fac = 0
for blk in ext_runs:
    for r in blk["runs"]:
        for rd in r["rounds"]:
            for t in rd["turns"]:
                if t["agent_name"].lower() == "moderator":
                    ef_fac += 1
                else:
                    ef_turns += 1
S["external"]["facilitator_turns"] = ef_fac
S["external"]["debater_turns"] = ef_turns

# ---------------------------------------------------------------------------
# RQ4: embedding-based inter-agent distance (diversity) per debate
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer

    emb_model = SentenceTransformer("all-MiniLM-L6-v2")
    div_rows = []
    for blk in runs:
        for r in blk["runs"]:
            b = f"B{r['baseline']}"
            per_round = []
            for rd in r["rounds"]:
                by_agent = defaultdict(list)
                for t in rd["turns"]:
                    if t["agent_name"].lower() == "moderator" or t.get("is_repair"):
                        continue
                    by_agent[t["agent_name"]].append(t["content"])
                if len(by_agent) < 2:
                    continue
                cents = []
                for a, texts in by_agent.items():
                    e = emb_model.encode(texts, normalize_embeddings=True)
                    c = e.mean(axis=0)
                    cents.append(c / np.linalg.norm(c))
                d = [1 - float(np.dot(x, y)) for x, y in combinations(cents, 2)]
                per_round.append(np.mean(d))
            if per_round:
                slope = float(np.polyfit(range(len(per_round)), per_round, 1)[0]) if len(per_round) > 1 else 0.0
                div_rows.append({"condition": b, "topic": r["topic_slug"], "dist": float(np.mean(per_round)), "slope": slope,
                                 "first": per_round[0], "last": per_round[-1]})
    dv = pd.DataFrame(div_rows)
    dv.to_csv(OUT / "diversity.csv", index=False)
    S["diversity"] = {
        b: {"dist": r2(dv[dv.condition == b].dist.mean()), "slope": r2(dv[dv.condition == b].slope.mean()),
            "first": r2(dv[dv.condition == b]["first"].mean()), "last": r2(dv[dv.condition == b]["last"].mean())}
        for b in BASELINES
    }
    S["diversity_tests"] = {
        "dist_B4_vs_B1": {k: r2(v) for k, v in mwu(dv[dv.condition == "B4"].dist, dv[dv.condition == "B1"].dist).items()},
        "slope_B4_vs_B1": {k: r2(v) for k, v in mwu(dv[dv.condition == "B4"].slope, dv[dv.condition == "B1"].slope).items()},
        "kruskal_dist": r2(stats.kruskal(*[dv[dv.condition == b].dist for b in BASELINES]).pvalue),
    }
except Exception as e:  # keep the rest of the stats usable without embeddings
    S["diversity_error"] = str(e)

# ---------------------------------------------------------------------------
# RQ3 (copied from the validation summaries for one-stop access)
# ---------------------------------------------------------------------------
S["rq3_turn"] = json.load(open(HA / "rq3_findings.json"))
S["rq3_round_topic"] = json.load(open(HA / "rq3_round_topic_findings.json"))

json.dump(S, open(OUT / "stats.json", "w"), indent=2, default=str)
print(json.dumps({k: S[k] for k in ["turn_pooled", "turn_tests", "round_pooled", "round_tests", "corpus_total", "repair_actions",
                                    "interventions_by_round_B4", "external", "rescore_argq"]}, indent=1, default=str)[:12000])
print("diversity:", S.get("diversity"), S.get("diversity_tests"), S.get("diversity_error"))
