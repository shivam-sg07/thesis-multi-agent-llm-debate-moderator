"""
revision/scripts/ch5_analyses.py  (supervisor's Chapter 5 comments)

A  length control        judge scores vs. word count; condition effects with length as covariate
B  shuffled-judge floor   "within one point" if the judge's scores were shuffled across items
C  without cherry-picking fallacy results with cherry-picking removed
E  paired / mixed models  debates matched by topic x replication: Wilcoxon signed-rank on
                          debate means, and a turn-level mixed model with a random intercept
                          per debate
F  rare-category kappa    prevalence, PABAK and Gwet's AC1 for the fallacy and unsupported decisions
Writes revision/results/ch5_analyses.json
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = {}
rng = np.random.default_rng(7)


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def cliff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


# ---------------------------------------------------------------- data
t = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
t["rid"] = t.run_id.str.replace("run_", "").astype(int)
words = {}
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        for rd in r["rounds"]:
            for x in rd["turns"]:
                words[(r["topic_slug"], int(r["run_id"]), x["turn_number"])] = len(re.findall(r"\S+", x["content"]))
t["words"] = [words.get((a, b, c)) for a, b, c in zip(t.topic_slug, t.rid, t.turn_num)]
t["rep"] = t.rid % 100
t["cell"] = t.topic_slug + "_" + t.rep.astype(str)
t["debate"] = t.topic_slug + "_" + t.run_id
fr = t[~t.is_repair.astype(bool)].copy()
fr["has_fallacy"] = (fr.fallacy_count > 0).astype(float)
types = fr.fallacy_types.fillna("")
fr["fallacy_no_cp"] = types.apply(lambda s: sum(1 for x in s.split(",") if x and x != "cherry_picking"))
fr["has_fallacy_no_cp"] = (fr.fallacy_no_cp > 0).astype(float)
CONDS = ["B1", "B2", "B3", "B4"]
METRICS = ["argument_quality", "factual_grounding", "fallacy_count"]

# ---------------------------------------------------------------- A length
A = {"mean_words_fresh": {c: r3(fr[fr.condition == c].words.mean()) for c in CONDS},
     "mean_words_all_turns": {c: r3(t[t.condition == c].words.mean()) for c in CONDS},
     "spearman_words_vs_score_fresh": {m: r3(stats.spearmanr(fr.words, fr[m], nan_policy="omit").statistic) for m in METRICS}}
import statsmodels.formula.api as smf  # noqa: E402

A["turn_level_with_length"] = {}
for m in METRICS:
    d = fr.dropna(subset=[m, "words"]).copy(); d["w100"] = d.words / 100
    res = {}
    for form, lab in [(f"{m} ~ C(condition, Treatment('B1'))", "no_length"), (f"{m} ~ C(condition, Treatment('B1')) + w100", "with_length")]:
        fit = smf.mixedlm(form, d, groups=d["debate"]).fit(reml=False)
        res[lab] = {c: {"coef": r3(fit.params[f"C(condition, Treatment('B1'))[T.{c}]"]),
                        "p": r3(fit.pvalues[f"C(condition, Treatment('B1'))[T.{c}]"])} for c in ["B2", "B3", "B4"]}
        if lab == "with_length":
            res["length_coef_per_100_words"] = {"coef": r3(fit.params["w100"]), "p": r3(fit.pvalues["w100"])}
    A["turn_level_with_length"][m] = res
# length-matched check: B4 vs B1 within word-count tertiles of B1
bins = np.quantile(fr.words.dropna(), [0, 1 / 3, 2 / 3, 1])
fr["wbin"] = pd.cut(fr.words, bins, include_lowest=True, labels=["short", "mid", "long"])
A["fallacy_rate_by_length_bin"] = {str(b): {c: r3(fr[(fr.wbin == b) & (fr.condition == c)].fallacy_count.mean()) for c in CONDS}
                                   for b in ["short", "mid", "long"]}
A["bin_edges_words"] = [r3(x) for x in bins]
OUT["A_length"] = A

# ---------------------------------------------------------------- B shuffled baseline
def within1_shuffle(h, l, n=10000):
    h, l = np.asarray(h, float), np.asarray(l, float)
    obs = float(np.mean(np.abs(h - l) <= 1))
    sims = np.array([np.mean(np.abs(h - rng.permutation(l)) <= 1) for _ in range(n)])
    return {"observed_pct": r3(100 * obs), "shuffled_mean_pct": r3(100 * sims.mean()),
            "shuffled_95pct": [r3(100 * np.quantile(sims, .025)), r3(100 * np.quantile(sims, .975))],
            "p_obs_le_shuffle": r3((sims >= obs).mean()),
            "always_5_pct": r3(100 * np.mean(np.abs(h - 5) <= 1)), "n": int(len(h))}


H = ROOT / ("human-annotations" if (ROOT / "human-annotations").is_dir() else "human-annotations-anon")
s1 = pd.read_csv(H / "turn_annotations_rows.csv")
B = {"study1_turn": {}}
for dim in ["argument_quality", "factual_grounding"]:
    d = s1[[f"h_{dim}", f"llm_{dim}", "debate_id", "turn_number"]].copy()
    for c_ in [f"h_{dim}", f"llm_{dim}"]:
        d[c_] = pd.to_numeric(d[c_], errors="coerce")
    d = d.dropna()
    # shuffle the judge's score across TURNS (one judge score per turn), keep every human rating fixed
    jt = d.groupby(["debate_id", "turn_number"])[f"llm_{dim}"].first().astype(float)
    keys = list(jt.index)
    obs = np.mean(np.abs(d[f"h_{dim}"].astype(float).values - d[f"llm_{dim}"].astype(float).values) <= 1)
    sims = []
    for _ in range(10000):
        perm = dict(zip(keys, rng.permutation(jt.values)))
        lv = np.array([perm[(a, b)] for a, b in zip(d.debate_id, d.turn_number)])
        sims.append(np.mean(np.abs(d[f"h_{dim}"].astype(float).values - lv) <= 1))
    sims = np.array(sims)
    B["study1_turn"][dim] = {"observed_pct": r3(100 * obs), "shuffled_mean_pct": r3(100 * sims.mean()),
                             "shuffled_95pct": [r3(100 * np.quantile(sims, .025)), r3(100 * np.quantile(sims, .975))],
                             "p": r3((sims >= obs).mean()),
                             "always_5_pct": r3(100 * np.mean(np.abs(d[f"h_{dim}"].astype(float) - 5) <= 1)), "n": int(len(d))}
B["study2"] = {}
for f, dims, key in [("round_quality_annotations_rows.csv", ["factual_consistency", "stance_integrity", "engagement_depth"], ["debate_id", "round"]),
                     ("topic_quality_annotations_rows.csv", ["overall_coherence", "position_drift"], ["debate_id", "agent_name"])]:
    s2 = pd.read_csv(H / f)
    for dim in dims:
        d = s2[key + [f"h_{dim}", f"llm_{dim}"]].copy()
        d[f"h_{dim}"] = pd.to_numeric(d[f"h_{dim}"], errors="coerce"); d[f"llm_{dim}"] = pd.to_numeric(d[f"llm_{dim}"], errors="coerce")
        d = d.dropna()
        jt = d.groupby(key)[f"llm_{dim}"].first(); keys = list(jt.index)
        obs = np.mean(np.abs(d[f"h_{dim}"].values - d[f"llm_{dim}"].values) <= 1)
        sims = []
        for _ in range(10000):
            perm = dict(zip(keys, rng.permutation(jt.values)))
            lv = np.array([perm[tuple(row)] for row in d[key].values])
            sims.append(np.mean(np.abs(d[f"h_{dim}"].values - lv) <= 1))
        sims = np.array(sims)
        B["study2"][dim] = {"observed_pct": r3(100 * obs), "shuffled_mean_pct": r3(100 * sims.mean()),
                            "shuffled_95pct": [r3(100 * np.quantile(sims, .025)), r3(100 * np.quantile(sims, .975))],
                            "p": r3((sims >= obs).mean()), "always_5_pct": r3(100 * np.mean(np.abs(d[f"h_{dim}"] - 5) <= 1)),
                            "n": int(len(d)), "judge_values": sorted(map(float, d[f"llm_{dim}"].unique()))}
OUT["B_shuffled_baseline"] = B

# ---------------------------------------------------------------- C without cherry-picking
dm = fr.groupby(["condition", "debate", "cell"]).agg(fall=("fallacy_count", "mean"), fall_nocp=("fallacy_no_cp", "mean"),
                                                     has=("has_fallacy", "mean"), has_nocp=("has_fallacy_no_cp", "mean"),
                                                     aq=("argument_quality", "mean"), fg=("factual_grounding", "mean"),
                                                     words=("words", "mean")).reset_index()
alltypes = [x for s in types for x in s.split(",") if x]
CP = {"share_of_detected_fallacies": {k: r3(100 * v / len(alltypes)) for k, v in pd.Series(alltypes).value_counts().items()},
     "turns_with_cherry_picking_pct": {c: r3(100 * fr[fr.condition == c].fallacy_types.fillna("").str.contains("cherry").mean()) for c in CONDS},
     "fallacies_per_turn": {c: {"all": r3(dm[dm.condition == c].fall.mean()), "without_cherry_picking": r3(dm[dm.condition == c].fall_nocp.mean())} for c in CONDS}}
tests, ps = {}, []
for metric in ["fall", "fall_nocp"]:
    for c in ["B1", "B2", "B3"]:
        x, y = dm[dm.condition == "B4"][metric], dm[dm.condition == c][metric]
        p = stats.mannwhitneyu(x, y).pvalue
        tests[f"{metric}|B4_vs_{c}"] = {"delta": r3(cliff(x, y)), "p": r3(p)}
CP["mwu_debate_level"] = tests
CP["note"] = "fall = fallacies per fresh turn, debate mean (as in the thesis); fall_nocp = same with cherry-picking removed"
OUT["C_without_cherry_picking"] = CP

# ---------------------------------------------------------------- E paired / mixed
E = {"wilcoxon_paired_by_cell": {}, "mwu_same_data": {}, "mixed_model_turn_level": {}}
for metric in ["fall", "fall_nocp", "aq", "fg"]:
    piv = dm.pivot_table(index="cell", columns="condition", values=metric)
    for c in ["B1", "B2", "B3"]:
        pr = piv[["B4", c]].dropna()
        E["wilcoxon_paired_by_cell"][f"{metric}|B4_vs_{c}"] = {"n_pairs": int(len(pr)), "median_diff": r3((pr.B4 - pr[c]).median()),
                                                              "p": r3(stats.wilcoxon(pr.B4, pr[c]).pvalue)}
        E["mwu_same_data"][f"{metric}|B4_vs_{c}"] = r3(stats.mannwhitneyu(pr.B4, pr[c]).pvalue)
for m, col in [("fallacy_count", "fallacy_count"), ("argument_quality", "argument_quality"), ("factual_grounding", "factual_grounding")]:
    d = fr.dropna(subset=[col]).copy()
    fit = smf.mixedlm(f"{col} ~ C(condition, Treatment('B1')) + C(topic_slug)", d, groups=d["debate"]).fit(reml=False)
    E["mixed_model_turn_level"][m] = {c: {"coef": r3(fit.params[f"C(condition, Treatment('B1'))[T.{c}]"]),
                                          "p": r3(fit.pvalues[f"C(condition, Treatment('B1'))[T.{c}]"])} for c in ["B2", "B3", "B4"]}
E["note"] = ("cells = topic x replication (run_id mod 100); each cell has one debate per condition. "
             "Mixed model: random intercept per debate, topic as fixed effect, fresh turns.")
OUT["E_paired"] = E

# ---------------------------------------------------------------- F rare-category kappa
def agree_stats(pairs):
    a = np.array(pairs, float); h, l = a[:, 0], a[:, 1]
    po = np.mean(h == l); ph, pl = h.mean(), l.mean()
    pe = ph * pl + (1 - ph) * (1 - pl)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    pi = (ph + pl) / 2; pe_ac1 = 2 * pi * (1 - pi)
    return {"n": int(len(a)), "human_prevalence_pct": r3(100 * ph), "judge_prevalence_pct": r3(100 * pl),
            "agreement_pct": r3(100 * po), "kappa": r3(kappa), "pabak": r3(2 * po - 1), "gwet_ac1": r3((po - pe_ac1) / (1 - pe_ac1)),
            "both_yes": int(((h == 1) & (l == 1)).sum()), "human_only": int(((h == 1) & (l == 0)).sum()),
            "judge_only": int(((h == 0) & (l == 1)).sum())}


fal = [(0 if r.h_fallacy == "none" else 1, 0 if r.llm_fallacy == "none" else 1) for r in s1.itertuples()
       if r.h_fallacy not in ("not_sure",) and isinstance(r.h_fallacy, str) and isinstance(r.llm_fallacy, str)]
uns = [(1 if r.h_unsupported_claim == "yes" else 0, 1 if r.llm_unsupported_claim == "yes" else 0) for r in s1.itertuples()
       if r.h_unsupported_claim in ("yes", "no") and r.llm_unsupported_claim in ("yes", "no")]
OUT["F_rare_category"] = {"study1_fallacy": agree_stats(fal), "study1_unsupported": agree_stats(uns)}
bl = ROOT / "revision/results/blind_study/blind_results.json"
if bl.exists():
    OUT["F_rare_category"]["blind_study_fallacy_note"] = "see blind_results.json extra.fallacy_majority_vs_judge (kappa 0.83, 8 of 39 turns flagged by judge)"

json.dump(OUT, open(ROOT / "revision/results/ch5_analyses.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
