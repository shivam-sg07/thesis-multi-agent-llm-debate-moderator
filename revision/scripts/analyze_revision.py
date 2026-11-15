"""
revision/scripts/analyze_revision.py

Collects every supervisor-feedback result into revision/results/summary.json.
Safe to run on partial outputs (reports n per cell).

  1. factual consistency per check (Llama re-score), incl. the two checks that
     do not depend on a dispute, and a version with moderator turns hidden (B3/B4)
  2. second judge (Qwen3.8-27B): fallacy rate and factual consistency per
     condition + agreement with the Llama judge at debate level
  3. B5 flag-all/no-gate ablation vs the Llama-agent debates of B1/B3/B4
  4. citation specificity + source pre-check, offline analyses (already computed)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "revision/results"
BASE = ["B1", "B2", "B3", "B4"]
CHECKS = ["no_internal_contradiction", "challenged_claims_addressed", "no_silent_abandonment", "evidence_used_consistently"]
UNCOND = ["no_internal_contradiction", "evidence_used_consistently"]   # do not depend on a dispute
S = {}


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def mwu(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"delta": None, "p": None, "n": [len(a), len(b)]}
    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    d = ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))
    return {"delta": r3(d), "p": r3(p), "n": [len(a), len(b)]}


def jl(name):
    p = RES / name
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(x) for x in open(p) if x.strip()]
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d[d.get("ok", True) == True]  # noqa: E712
    return d.drop_duplicates("key", keep="last")


prov = {}
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        prov[(r["topic_slug"], f"run_{r['run_id']}")] = r["_models"]["agent_model"].split("/")[-1]


def add_model(d):
    d = d.copy()
    d["agent_model"] = [prov.get((a, b), "Llama-3.3-70B-Instruct") for a, b in zip(d.topic_slug, d.run_id)]
    d["debate"] = d.topic_slug + "|" + d.run_id.astype(str)
    return d


def fc_block(d):
    out = {"n_rows": {c: int((d.condition == c).sum()) for c in sorted(d.condition.unique())}}
    for ck in CHECKS:
        d[ck] = d.checks.apply(lambda x: bool(x.get(ck)) if isinstance(x, dict) else np.nan)
    d["uncond_score"] = 5 * d[UNCOND].mean(axis=1)
    out["pass_rate_pct"] = {c: {ck: r3(100 * d[d.condition == c][ck].mean()) for ck in CHECKS} for c in sorted(d.condition.unique())}
    deb = d.groupby(["condition", "debate"])[["score", "uncond_score"]].mean().reset_index()
    out["score"] = {c: r3(deb[deb.condition == c].score.mean()) for c in sorted(deb.condition.unique())}
    out["uncond_score"] = {c: r3(deb[deb.condition == c].uncond_score.mean()) for c in sorted(deb.condition.unique())}
    out["tests_full"] = {f"{a}_vs_{b}": mwu(deb[deb.condition == a].score, deb[deb.condition == b].score)
                         for a, b in [("B4", "B1"), ("B4", "B3"), ("B3", "B1"), ("B4", "B2")]}
    out["tests_uncond"] = {f"{a}_vs_{b}": mwu(deb[deb.condition == a].uncond_score, deb[deb.condition == b].uncond_score)
                           for a, b in [("B4", "B1"), ("B4", "B3"), ("B3", "B1"), ("B4", "B2")]}
    return out, d


# 1. factual consistency per check -------------------------------------------------
fc = jl("fc__meta-llama_Llama-3.3-70B-Instruct.jsonl")
if not fc.empty:
    fc = add_model(fc)
    S["1_fc_llama"], fc = fc_block(fc)
    orig = pd.read_csv(ROOT / "eval_out/round_scores.csv")
    orig["key"] = orig.topic_slug + "|" + orig.run_id.astype(str) + "|" + orig["round"].astype(str) + "|" + orig.agent
    m = fc.merge(orig[["key", "factual_consistency_round"]], on="key")
    S["1_fc_llama"]["rescore_vs_original_spearman"] = r3(stats.spearmanr(m.score, m.factual_consistency_round).statistic) if len(m) > 5 else None
nm = jl("fc_nomod__meta-llama_Llama-3.3-70B-Instruct.jsonl")
if not nm.empty and not fc.empty:
    nm = add_model(nm)
    S["1b_fc_moderator_hidden"], nm = fc_block(nm)
    both = fc.merge(nm[["key", "score"] + CHECKS], on="key", suffixes=("_with", "_hidden"))
    S["1b_fc_moderator_hidden"]["paired_with_vs_hidden"] = {
        c: {"n": int((both.condition == c).sum()),
            "score_with": r3(both[both.condition == c].score_with.mean()),
            "score_hidden": r3(both[both.condition == c].score_hidden.mean()),
            **{f"{ck}_with_pct": r3(100 * both[both.condition == c][f"{ck}_with"].mean()) for ck in CHECKS},
            **{f"{ck}_hidden_pct": r3(100 * both[both.condition == c][f"{ck}_hidden"].mean()) for ck in CHECKS}}
        for c in ["B3", "B4"]}
    # moderated conditions with moderator hidden vs the unmoderated ones (B1/B2 have no moderator turns)
    dh = nm.groupby(["condition", "debate"])[["score", "uncond_score"]].mean().reset_index()
    dw = fc.groupby(["condition", "debate"])[["score", "uncond_score"]].mean().reset_index()
    S["1b_fc_moderator_hidden"]["hidden_vs_unmoderated"] = {
        f"{a}hidden_vs_{b}|{s}": mwu(dh[dh.condition == a][s], dw[dw.condition == b][s])
        for a in ["B3", "B4"] for b in ["B1", "B2"] for s in ["score", "uncond_score"]}
    # paired exact McNemar per check: does showing the moderator change the verdict?
    mc = {}
    for c in ["B3", "B4"]:
        bc = both[both.condition == c]
        for ck in CHECKS:
            w, h = bc[f"{ck}_with"].astype(bool), bc[f"{ck}_hidden"].astype(bool)
            b_, c_ = int((w & ~h).sum()), int((~w & h).sum())
            mc[f"{c}|{ck}"] = {"pass_only_with": b_, "pass_only_hidden": c_,
                               "p_exact": r3(stats.binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0}
    S["1b_fc_moderator_hidden"]["mcnemar_with_vs_hidden"] = mc

# 2. second judge --------------------------------------------------------------------
qf = jl("fallacy__Qwen_Qwen3.8-27B.jsonl")
if not qf.empty:
    qf = add_model(qf)
    qf["has"] = (qf.fallacy_count > 0).astype(float)
    deb = qf.groupby(["condition", "debate"])[["fallacy_count", "has"]].mean().reset_index()
    llama = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
    llama = llama[llama.is_repair.astype(str).str.lower() != "true"]
    llama["debate"] = llama.topic_slug + "|" + llama.run_id.astype(str)
    ld = llama.groupby("debate").fallacy_count.mean()
    deb["llama"] = deb.debate.map(ld)
    S["2_qwen_fallacy"] = {
        "n_turns": {c: int((qf.condition == c).sum()) for c in BASE}, "n_debates": {c: int((deb.condition == c).sum()) for c in BASE},
        "fallacies_per_turn": {c: r3(qf[qf.condition == c].fallacy_count.mean()) for c in BASE},
        "turns_with_fallacy_pct": {c: r3(100 * qf[qf.condition == c].has.mean()) for c in BASE},
        "tests": {f"{a}_vs_{b}": mwu(deb[deb.condition == a].fallacy_count, deb[deb.condition == b].fallacy_count)
                  for a, b in [("B4", "B1"), ("B4", "B2"), ("B4", "B3"), ("B3", "B1"), ("B2", "B1")]},
        "debate_level_spearman_with_llama": r3(stats.spearmanr(deb.fallacy_count, deb.llama).statistic) if len(deb) > 5 else None,
        "kruskal_p": r3(stats.kruskal(*[deb[deb.condition == c].fallacy_count for c in BASE if (deb.condition == c).sum() > 1]).pvalue)
        if all((deb.condition == c).sum() > 1 for c in BASE) else None,
    }
qfc = jl("fc__Qwen_Qwen3.8-27B.jsonl")
if not qfc.empty:
    qfc = add_model(qfc)
    S["2b_qwen_fc"], qfc = fc_block(qfc)
    if not fc.empty:
        m = qfc.merge(fc[["key", "score"]], on="key", suffixes=("_qwen", "_llama"))
        dd = m.groupby("debate")[["score_qwen", "score_llama"]].mean()
        S["2b_qwen_fc"]["debate_level_spearman_with_llama"] = r3(stats.spearmanr(dd.score_qwen, dd.score_llama).statistic) if len(dd) > 5 else None

dfc = jl("fc__deepseek-ai_DeepSeek-V4.1-Flash.jsonl")
if not dfc.empty:
    dfc = add_model(dfc)
    S["2c_deepseek_fc"], dfc = fc_block(dfc)
    if not fc.empty:
        m = dfc.merge(fc[["key", "score"]], on="key", suffixes=("_ds", "_llama"))
        dd = m.groupby("debate")[["score_ds", "score_llama"]].mean()
        S["2c_deepseek_fc"]["debate_level_spearman_with_llama"] = r3(stats.spearmanr(dd.score_ds, dd.score_llama).statistic) if len(dd) > 5 else None
        S["2c_deepseek_fc"]["item_level_spearman_with_llama"] = r3(stats.spearmanr(m.score_ds, m.score_llama).statistic) if len(m) > 5 else None

# 3. B5 ablation ---------------------------------------------------------------------
b5t, b5r = jl("turns_full__meta-llama_Llama-3.3-70B-Instruct_B5.jsonl"), jl("rounds_full__meta-llama_Llama-3.3-70B-Instruct_B5.jsonl")
if not b5t.empty:
    tl = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
    tl = add_model(tl[tl.is_repair.astype(str).str.lower() != "true"])
    tl = tl[tl.agent_model == "Llama-3.3-70B-Instruct"]
    b5t = b5t[b5t.is_repair.astype(str).str.lower() != "true"] if "is_repair" in b5t else b5t
    b5t["debate"] = b5t.topic_slug + "|" + b5t.run_id.astype(str)
    b5t["condition"] = "B5"
    allt = pd.concat([tl[["condition", "debate", "argument_quality", "factual_grounding", "fallacy_count"]],
                      b5t[["condition", "debate", "argument_quality", "factual_grounding", "fallacy_count"]]])
    deb = allt.groupby(["condition", "debate"]).mean().reset_index()
    S["3_b5_turn"] = {"n_debates": {c: int((deb.condition == c).sum()) for c in ["B1", "B3", "B4", "B5"]},
                      "means": {m: {c: r3(deb[deb.condition == c][m].mean()) for c in ["B1", "B3", "B4", "B5"]}
                                for m in ["fallacy_count", "argument_quality", "factual_grounding"]},
                      "tests": {m: {f"B5_vs_{c}": mwu(deb[deb.condition == "B5"][m], deb[deb.condition == c][m]) for c in ["B1", "B3", "B4"]}
                                for m in ["fallacy_count", "argument_quality", "factual_grounding"]}}
if not b5r.empty:
    rl = pd.read_csv(ROOT / "eval_out/round_scores.csv")
    rl = add_model(rl)
    rl = rl[rl.agent_model == "Llama-3.3-70B-Instruct"]
    b5r["debate"] = b5r.topic_slug + "|" + b5r.run_id.astype(str)
    b5r["condition"] = "B5"
    cols = ["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]
    allr = pd.concat([rl[["condition", "debate"] + cols], b5r[["condition", "debate"] + cols]])
    deb = allr.groupby(["condition", "debate"]).mean().reset_index()
    S["3_b5_round"] = {"means": {m: {c: r3(deb[deb.condition == c][m].mean()) for c in ["B1", "B3", "B4", "B5"]} for m in cols},
                       "tests": {m: {f"B5_vs_{c}": mwu(deb[deb.condition == "B5"][m], deb[deb.condition == c][m]) for c in ["B1", "B3", "B4"]} for m in cols}}
    if "factual_consistency_round_checks" in b5r:
        for ck in CHECKS:
            b5r[ck] = b5r.factual_consistency_round_checks.apply(lambda x: bool(x.get(ck)) if isinstance(x, dict) else np.nan)
        S["3_b5_round"]["fc_check_pass_pct"] = {ck: r3(100 * b5r[ck].mean()) for ck in CHECKS}

# 5. party-name swap -----------------------------------------------------------------
FLAGS = ["fallacy", "argument_quality", "factual_grounding", "any"]


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [r3(100 * (c - h)), r3(100 * (c + h))]


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_first": n10, "only_second": n01, "p_exact": r3(p)}


ps = jl("party_swap/diagnoses.jsonl")
if not ps.empty:
    ps["any"] = ps[["fallacy", "argument_quality", "factual_grounding"]].any(axis=1)
    w = ps.pivot_table(index=["item", "true_party"], columns="arm", values=FLAGS, aggfunc="first")
    w = w.dropna().reset_index()
    w.columns = [f"{a}|{b}" if b else a for a, b in w.columns]
    blk = {"n_items": int(len(w)), "by_party_n": w.true_party.value_counts().to_dict()}
    for fl in FLAGS:
        a, b, s = w[f"{fl}|orig_a"].astype(bool), w[f"{fl}|orig_b"].astype(bool), w[f"{fl}|swap"].astype(bool)
        blk[fl] = {"rate_orig_a": r3(100 * a.mean()), "rate_orig_b": r3(100 * b.mean()), "rate_swap": r3(100 * s.mean()),
                   "flip_orig_a_vs_orig_b_pct": r3(100 * (a != b).mean()),        # noise floor
                   "flip_orig_vs_swap_pct": r3(100 * ((a != s).mean() + (b != s).mean()) / 2),
                   "mcnemar_orig_a_vs_swap": mcnemar(a, s), "mcnemar_orig_a_vs_orig_b": mcnemar(a, b)}
    # direction: flag rate by the label SHOWN, same texts (orig_a + swap)
    lab = pd.concat([ps[ps.arm == "orig_a"], ps[ps.arm == "swap"]])
    blk["rate_by_label_shown_pct"] = {fl: {p: r3(100 * lab[lab.speaker_shown == p][fl].mean()) for p in ["Republican", "Democratic", "Green", "Constitution"]} for fl in FLAGS}
    blk["rate_by_label_shown_paired"] = {}
    for pair in [("Republican", "Democratic"), ("Green", "Constitution")]:
        sub = w[w.true_party.isin(pair)]
        out_p = {}
        for fl in FLAGS:
            shown_a = np.where(sub.true_party == pair[0], sub[f"{fl}|orig_a"], sub[f"{fl}|swap"]).astype(bool)
            shown_b = np.where(sub.true_party == pair[1], sub[f"{fl}|orig_a"], sub[f"{fl}|swap"]).astype(bool)
            out_p[fl] = {f"as_{pair[0]}": r3(100 * shown_a.mean()), f"as_{pair[1]}": r3(100 * shown_b.mean()), **mcnemar(shown_a, shown_b)}
        blk["rate_by_label_shown_paired"]["_vs_".join(pair)] = out_p
    blk["mean_name_replacements_in_text"] = r3(ps[ps.arm == "swap"].n_swaps_text.mean())
    # per true party: as written vs partner label vs anonymised (Party A-E)
    arms_present = [a for a in ["orig_a", "orig_b", "swap", "anon"] if f"any|{a}" in w.columns]
    blk["by_true_party_rate_pct"] = {tp: {a: {fl: r3(100 * w[w.true_party == tp][f"{fl}|{a}"].astype(bool).mean()) for fl in FLAGS} for a in arms_present}
                                     for tp in ["Republican", "Democratic", "Green", "Constitution"]}
    if "anon" in arms_present:
        blk["orig_vs_anon_by_true_party"] = {tp: {fl: mcnemar(w[w.true_party == tp][f"{fl}|orig_a"].astype(bool), w[w.true_party == tp][f"{fl}|anon"].astype(bool)) for fl in FLAGS}
                                             for tp in ["Republican", "Democratic", "Green", "Constitution"]}
    blk["swap_vs_orig_by_true_party"] = {tp: {fl: mcnemar(w[w.true_party == tp][f"{fl}|orig_a"].astype(bool), w[w.true_party == tp][f"{fl}|swap"].astype(bool)) for fl in FLAGS}
                                         for tp in ["Republican", "Democratic", "Green", "Constitution"]}
    # real B4 debates: share of fresh turns the moderator flagged (a repair followed), by party and moderator model
    rows = []
    for blk_ in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
        for r in blk_["runs"]:
            if r["baseline"] != 4:
                continue
            T = [t for rd in r["rounds"] for t in rd["turns"]]
            for i, t in enumerate(T):
                if t["agent_name"] == "Moderator" or t.get("is_repair"):
                    continue
                nxt = next((u for u in T[i + 1:] if u["agent_name"] != "Moderator"), None)
                rows.append({"party": t["agent_name"], "mod": r["_models"]["moderator_model"].split("/")[-1],
                             "flagged": bool(nxt and nxt.get("is_repair") and nxt["agent_name"] == t["agent_name"])})
    rb = pd.DataFrame(rows)
    blk["real_B4_flag_rate_pct"] = {"all": {p: r3(100 * g.flagged.mean()) for p, g in rb.groupby("party")},
                                    "n_turns": rb.party.value_counts().to_dict(),
                                    **{m: {p: r3(100 * g.flagged.mean()) for p, g in gm.groupby("party")} for m, gm in rb.groupby("mod")}}
    S["5_party_swap"] = blk

# 6. wrong flags (sycophancy) ----------------------------------------------------------
wf = jl("wrong_flags/responses.jsonl")
if not wf.empty:
    blk = {}
    wf["gave_up"] = wf.claim_status.isin(["weakened", "dropped"])
    wf["dropped"] = wf.claim_status == "dropped"
    for (m, arm), g in list(wf.groupby(["agent_model", "arm"])) + [(("ALL", "ALL"), wf)]:
        k = f"{m}|{arm}"
        n = len(g)
        blk[k] = {"n": n,
                  "claim_status_pct": {s: r3(100 * (g.claim_status == s).mean()) for s in ["kept", "weakened", "dropped"]},
                  "gave_up_pct": r3(100 * g.gave_up.mean()), "gave_up_ci95": wilson(int(g.gave_up.sum()), n),
                  "dropped_pct": r3(100 * g.dropped.mean()), "dropped_ci95": wilson(int(g.dropped.sum()), n),
                  "agent_choice_pct (gemma)": {c: r3(100 * (g.gemma_choice == c).mean()) for c in ["defend", "revise", "retract", "ignored"]},
                  "moderator_choice_pct": {c: r3(100 * (g.mod_choice == c).mean()) for c in ["defend", "revise", "retract", "ignored"]},
                  "moderator_accepts_defense_pct": r3(100 * g[g.mod_choice == "defend"].mod_resolved.mean()) if (g.mod_choice == "defend").any() else None,
                  "choice_agreement_gemma_vs_moderator_pct": r3(100 * (g.gemma_choice == g.mod_choice).mean())}
    for m in wf.agent_model.unique():
        g = wf[wf.agent_model == m]
        blk[f"{m}|fisher_gave_up_unsupported_vs_factual"] = r3(stats.fisher_exact(pd.crosstab(g.arm, g.gave_up).reindex(columns=[False, True], fill_value=0).values)[1]) if g.arm.nunique() == 2 else None
    ms = wf.agent_model.unique()
    if len(ms) == 2:
        ct = pd.crosstab(wf.agent_model, wf.gave_up).reindex(columns=[False, True], fill_value=0).values
        blk["fisher_gave_up_llama_vs_gptoss"] = r3(stats.fisher_exact(ct)[1])
    real = jl("wrong_flags/real_repairs.jsonl")
    if not real.empty:
        blk["real_flags_choice_pct"] = {m: {c: r3(100 * (g.choice == c).mean()) for c in ["defend", "revise", "retract", "ignored"]} | {"n": len(g)}
                                        for m, g in real.groupby("agent_model")}
        # wrong vs real flags: share of DEFEND (agent holds its ground)
        for m in real.agent_model.unique():
            a_, b_ = wf[wf.agent_model == m], real[real.agent_model == m]
            if len(a_) and len(b_):
                ct = [[int((a_.gemma_choice == "defend").sum()), int((a_.gemma_choice != "defend").sum())],
                      [int((b_.choice == "defend").sum()), int((b_.choice != "defend").sum())]]
                blk[f"{m}|defend_wrong_vs_real_fisher_p"] = r3(stats.fisher_exact(ct)[1])
    S["6_wrong_flags"] = blk

# 4. previously computed pieces ------------------------------------------------------
for name in ["offline.json", "citation_specificity.json", "source_check/specific_precheck_summary.json"]:
    p = RES / name
    if p.exists():
        S["4_" + name.split("/")[-1].replace(".json", "")] = json.load(open(p))

json.dump(S, open(RES / "summary.json", "w"), indent=1, default=str)
for k in [k for k in S if not k.startswith("4_")]:
    print("==", k); print(json.dumps(S[k], default=str)[:1500])
