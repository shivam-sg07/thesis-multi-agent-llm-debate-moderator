"""
thesis/scripts/make_figures.py

Draws every data figure in the thesis from thesis/data/stats.json (written by
analyze.py) plus the raw evaluation CSVs. Output: thesis/figures/*.pdf

Run from the project root:  venv/bin/python thesis/scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "thesis" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
S = json.load(open(ROOT / "thesis" / "data" / "stats.json"))

# --- style ----------------------------------------------------------------
INK = "#1d1d1b"
INK2 = "#52514e"
GRID = "#e4e3df"
COL = {"B1": "#8a8984", "B2": "#eb6834", "B3": "#1baf7a", "B4": "#2a78d6", "EXT": "#c98500"}
HUMAN = "#b5b4ae"
BASE = ["B1", "B2", "B3", "B4"]
BLAB = {"B1": "B1 No moderator", "B2": "B2 Static prompt", "B3": "B3 Fact-checker", "B4": "B4 Full mediator"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})
W = 6.0  # full text width in inches


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def errbars(ax, xs, means, cis, color=INK2):
    lo = [m - c[0] for m, c in zip(means, cis)]
    hi = [c[1] - m for m, c in zip(means, cis)]
    ax.errorbar(xs, means, yerr=[lo, hi], fmt="none", ecolor=color, elinewidth=0.9, capsize=2.5, capthick=0.9)


# --- 1. Fallacies per turn + share of turns with a fallacy ----------------
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
for ax, key, title, fmt in [
    (axes[0], "fallacy_count", "Fallacies per fresh turn", "{:.3f}"),
    (axes[1], "has_fallacy", "Share of fresh turns with a fallacy", "{:.0%}"),
]:
    pooled = [S["turn_pooled"][b][key] for b in BASE]
    dl = S["turn_debate_level"][key]
    # CI comes from the debate-level bootstrap, centred on the debate-level mean
    xs = np.arange(4)
    ax.bar(xs, pooled, width=0.6, color=[COL[b] for b in BASE], edgecolor="white", linewidth=1)
    errbars(ax, xs, [dl[b]["mean"] for b in BASE], [dl[b]["ci"] for b in BASE])
    for x, v in zip(xs, pooled):
        ax.text(x, v / 2, fmt.format(v), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(xs, [b for b in BASE])
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", visible=False)
    if key == "has_fallacy":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "fallacy_by_baseline")

# --- 2. Fallacy type composition -------------------------------------------
types = ["cherry_picking", "false_dilemma", "hasty_generalization", "strawman"]
tlab = {"cherry_picking": "Cherry-picking", "false_dilemma": "False dilemma",
        "hasty_generalization": "Hasty generalisation", "strawman": "Strawman"}
tcol = {"cherry_picking": "#2a78d6", "false_dilemma": "#eb6834", "hasty_generalization": "#1baf7a", "strawman": "#6250d6"}
fig, ax = plt.subplots(figsize=(W, 1.9))
for i, b in enumerate(reversed(BASE)):
    left = 0
    for t in types:
        n = S["fallacy_types_by_baseline"][b].get(t, 0) / S["n_fresh"][b]
        ax.barh(i, n, left=left, color=tcol[t], height=0.6, edgecolor="white", linewidth=1,
                label=tlab[t] if i == 0 else None)
        if n > 0.03:
            ax.text(left + n / 2, i, f"{n:.2f}", ha="center", va="center", color="white", fontsize=7.5)
        left += n
ax.set_yticks(range(4), [BLAB[b] for b in reversed(BASE)])
ax.set_xlabel("Detected fallacies per fresh turn, by type")
ax.grid(axis="y", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.25))
save(fig, "fallacy_types")

# --- 3. Turn-level argument quality and factual grounding ------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
for ax, key, title in [(axes[0], "argument_quality", "Argument quality"), (axes[1], "factual_grounding", "Factual grounding")]:
    dl = S["turn_debate_level"][key]
    xs = np.arange(4)
    means = [dl[b]["mean"] for b in BASE]
    ax.scatter(xs, means, s=46, color=[COL[b] for b in BASE], zorder=3, edgecolor="white", linewidth=1.2)
    errbars(ax, xs, means, [dl[b]["ci"] for b in BASE])
    for x, m in zip(xs, means):
        ax.text(x + 0.12, m, f"{m:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(xs, BASE)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylim(4.3, 4.9)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.grid(axis="x", visible=False)
save(fig, "turn_quality_by_baseline")

# --- 4. Round-level dimensions ---------------------------------------------
rdims = [("factual_consistency_round", "Factual consistency"), ("stance_integrity_round", "Stance integrity"),
         ("engagement_depth_round", "Engagement depth")]
fig, ax = plt.subplots(figsize=(W, 2.4))
wbar = 0.19
for j, b in enumerate(BASE):
    xs = np.arange(3) + (j - 1.5) * wbar
    means = [S["round_debate_level"][d][b]["mean"] for d, _ in rdims]
    cis = [S["round_debate_level"][d][b]["ci"] for d, _ in rdims]
    ax.bar(xs, means, width=wbar, color=COL[b], edgecolor="white", linewidth=1, label=BLAB[b])
    errbars(ax, xs, means, cis)
ax.set_xticks(range(3), [l for _, l in rdims])
ax.set_ylim(2, 5.2)
ax.set_ylabel("Mean judge score (0–5)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "round_by_baseline")

# --- 5. Per-topic small multiples: fallacy rate and round factual consistency
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
topics = ["Immigration", "Climate", "Economy"]
for ax, (src, key, title) in zip(axes, [("turn_by_topic", "fallacy_count", "Fallacies per fresh turn"),
                                        ("round_by_topic", "factual_consistency_round", "Round factual consistency")]):
    for j, b in enumerate(BASE):
        xs = np.arange(3) + (j - 1.5) * wbar
        vals = [S[src][key][t][b] for t in topics]
        ax.bar(xs, vals, width=wbar, color=COL[b], edgecolor="white", linewidth=1, label=b)
    ax.set_xticks(range(3), topics)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    if key == "factual_consistency_round":
        ax.set_ylim(2.5, 5)
axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(1.1, 1.28))
save(fig, "by_topic")

# --- 6. De-saturated argument quality (n = 36) -------------------------------
ra = S["rescore_argq"]
fig, ax = plt.subplots(figsize=(W * 0.62, 2.1))
xs = np.arange(4)
means = [ra["debate"][b] for b in BASE]
ax.scatter(xs, means, s=46, color=[COL[b] for b in BASE], zorder=3, edgecolor="white", linewidth=1.2)
errbars(ax, xs, means, [ra["ci"][b] for b in BASE])
for x, m in zip(xs, means):
    ax.text(x + 0.12, m, f"{m:.2f}", va="center", fontsize=7.5)
ax.set_xticks(xs, BASE)
ax.set_xlim(-0.5, 3.6)
ax.set_ylabel("Argument quality (strict rubric)")
ax.grid(axis="x", visible=False)
save(fig, "rescore_argq")

# --- 7. Trajectories across rounds ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3))
rounds = ["1", "2", "3", "4", "5"]
for ax, key, title in [(axes[0], "argument_quality", "Argument quality by round"),
                       (axes[1], "fallacy_count", "Fallacies per fresh turn by round")]:
    for b in BASE:
        ys = [S["turn_by_round"][b][r][key] for r in rounds]
        ax.plot(range(1, 6), ys, color=COL[b], lw=2 if b == "B4" else 1.4, marker="o", ms=4.5,
                markeredgecolor="white", markeredgewidth=0.8, label=b)
    ax.set_xticks(range(1, 6))
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.set_xlim(0.8, 5.2)
axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(1.1, 1.28))
fig.supxlabel("Round (rounds 4 and 5 exist only in the 4- and 5-round debates)", fontsize=8, y=-0.04)
save(fig, "trajectory")

# --- 8. B4: flag rate per round + interventions by trigger -------------------
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1, 1.25]})
fr = S["flag_rate_by_round_B4"]
rs = sorted(fr, key=int)
rates = [fr[r]["rate"] for r in rs]
axes[0].bar(range(len(rs)), rates, color=COL["B4"], width=0.6, edgecolor="white")
for i, r in enumerate(rs):
    axes[0].text(i, rates[i] + 0.01, f"{rates[i]:.0%}", ha="center", fontsize=7.5)
axes[0].set_xticks(range(len(rs)), [f"R{r}" for r in rs])
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_title("Share of fresh B4 turns flagged", fontsize=9, loc="left", color=INK)
axes[0].grid(axis="x", visible=False)
it = S["interventions_by_type"]["B4"]
items = [("Argument quality", it.get("argument_quality", 0)), ("Factual grounding", it.get("factual_grounding", 0)),
         ("Fallacy", it.get("fallacy", 0)), ("Unresolved notice", it.get("unresolved", 0)),
         ("Stagnation round end", it.get("stagnation", 0)), ("Tmax round end", it.get("tmax", 0)),
         ("Final summary", it.get("final_summary", 0)), ("Round-level notice", it.get("round_level", 0)),
         ("Topic-level notice", it.get("topic_level", 0))]
ys = np.arange(len(items))[::-1]
axes[1].barh(ys, [v for _, v in items], color=COL["B4"], height=0.6, edgecolor="white")
for y, (_, v) in zip(ys, items):
    axes[1].text(v + 1.5, y, str(v), va="center", fontsize=7.5)
axes[1].set_yticks(ys, [l for l, _ in items])
axes[1].set_title("B4 interventions by trigger (15 debates)", fontsize=9, loc="left", color=INK)
axes[1].grid(axis="y", visible=False)
axes[1].set_xlim(0, 125)
fig.subplots_adjust(wspace=0.75)
save(fig, "b4_interventions")

# --- 9. Repair actions ----------------------------------------------------------
ra_ = S["repair_actions"]
acts = [("DEFEND", "#2a78d6"), ("REVISE", "#eb6834"), ("RETRACT", "#1baf7a")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"width_ratios": [1, 1.6]})
tot = sum(ra_.get(a, 0) for a, _ in acts)
ys = np.arange(3)[::-1]
for y, (a, c) in zip(ys, acts):
    v = ra_.get(a, 0)
    axes[0].barh(y, v, color=c, height=0.6, edgecolor="white")
    axes[0].text(v + 2, y, f"{v} ({v / tot:.0%})", va="center", fontsize=7.5)
axes[0].set_yticks(ys, [a.title() for a, _ in acts])
axes[0].set_xlim(0, 140)
axes[0].set_xlabel("Classified repair turns (B4)")
axes[0].grid(axis="y", visible=False)
byr = S["repair_actions_by_round"]
rr = sorted(byr, key=int)
bottom = np.zeros(len(rr))
for a, c in acts:
    vals = np.array([byr[r].get(a, 0) for r in rr])
    axes[1].bar(range(len(rr)), vals, bottom=bottom, color=c, width=0.6, edgecolor="white", linewidth=1, label=a.title())
    bottom += vals
axes[1].set_xticks(range(len(rr)), [f"R{r}" for r in rr])
axes[1].set_ylabel("Repair turns")
axes[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
axes[1].grid(axis="x", visible=False)
fig.subplots_adjust(wspace=0.35)
save(fig, "repair_actions")

# --- 10. Party profiles B1 vs B4 (dumbbell) ------------------------------------
parties = ["Democratic", "Green", "Libertarian", "Republican", "Constitution"]
fig, axes = plt.subplots(1, 3, figsize=(W, 2.0), sharey=True)
for ax, key, title in [(axes[0], "argument_quality", "Argument quality"), (axes[1], "factual_grounding", "Factual grounding"),
                       (axes[2], "fallacy_count", "Fallacies / turn")]:
    for i, p in enumerate(parties[::-1]):
        v1 = S["party_profiles"]["B1"][p][key]
        v4 = S["party_profiles"]["B4"][p][key]
        ax.plot([v1, v4], [i, i], color=GRID, lw=2.5, zorder=1)
        ax.scatter([v1], [i], color=COL["B1"], s=30, zorder=2, label="B1" if i == 0 else None)
        ax.scatter([v4], [i], color=COL["B4"], s=30, zorder=3, label="B4" if i == 0 else None)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(5), parties[::-1])
axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32))
save(fig, "party_profiles")

# --- 11. Diversity: semantic inter-agent distance -------------------------------
dv = pd.read_csv(ROOT / "thesis" / "data" / "diversity.csv")
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2))
for ax, key, title in [(axes[0], "dist", "Mean inter-agent semantic distance"),
                       (axes[1], "slope", "Change in distance per round")]:
    data = [dv[dv.condition == b][key].values for b in BASE]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": INK, "lw": 1},
                    whiskerprops={"color": INK2, "lw": 0.8}, capprops={"color": INK2, "lw": 0.8},
                    flierprops={"marker": "", "markersize": 0})
    for patch, b in zip(bp["boxes"], BASE):
        patch.set_facecolor(COL[b])
        patch.set_alpha(0.35)
        patch.set_edgecolor(COL[b])
    rng = np.random.default_rng(1)
    for i, d in enumerate(data):
        ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(d)), d, s=10, color=COL[BASE[i]], zorder=3)
    ax.set_xticks(range(1, 5), BASE)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    if key == "slope":
        ax.axhline(0, color=INK2, lw=0.7, ls="--")
save(fig, "diversity")

# --- 12. RQ3: turn-level agreement vs human ceiling ------------------------------
tn = S["rq3_turn"]["turn_numeric"]
ce = S["rq3_turn"]["human_ceiling_turn"]
dims = [("argument_quality", "Argument quality"), ("factual_grounding", "Factual grounding"), ("responsiveness", "Responsiveness")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1, 1.05]})
xs = np.arange(3)
j = [tn[d]["within_1_pct"] for d, _ in dims]
h = [ce[d]["within_1_pct"] for d, _ in dims]
axes[0].bar(xs - 0.17, j, width=0.32, color=COL["B4"], label="Judge vs human", edgecolor="white")
axes[0].bar(xs + 0.17, h, width=0.32, color=HUMAN, label="Human vs human", edgecolor="white")
for x, a, b in zip(xs, j, h):
    axes[0].text(x - 0.17, a + 1, f"{a:.1f}", ha="center", fontsize=7)
    axes[0].text(x + 0.17, b + 1, f"{b:.1f}", ha="center", fontsize=7)
axes[0].set_xticks(xs, ["Argument\nquality", "Factual\ngrounding", "Respon-\nsiveness"])
axes[0].set_ylim(60, 104)
axes[0].set_ylabel("Ratings within ±1 point (%)")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7)
axes[0].grid(axis="x", visible=False)
axes[0].set_title("Turn-level agreement", fontsize=9, loc="left", color=INK)
kr = S["rq3_turn"]["krippendorff"]
rt = S["rq3_round_topic"]
kd = [("Arg. quality", kr["argument_quality"]["human_only"], kr["argument_quality"]["human_plus_llm"]),
      ("Fact. grounding", kr["factual_grounding"]["human_only"], kr["factual_grounding"]["human_plus_llm"]),
      ("Responsiveness", kr["responsiveness"]["human_only"], kr["responsiveness"]["human_plus_llm"]),
      ("Engagement depth", rt["round"]["engagement_depth"]["alpha_human"], rt["round"]["engagement_depth"]["alpha_human_plus_llm"]),
      ("Stance integrity", rt["round"]["stance_integrity"]["alpha_human"], rt["round"]["stance_integrity"]["alpha_human_plus_llm"]),
      ("Fact. consistency", rt["round"]["factual_consistency"]["alpha_human"], rt["round"]["factual_consistency"]["alpha_human_plus_llm"]),
      ("Coherence", rt["topic"]["overall_coherence"]["alpha_human"], rt["topic"]["overall_coherence"]["alpha_human_plus_llm"]),
      ("Position drift", rt["topic"]["position_drift"]["alpha_human"], rt["topic"]["position_drift"]["alpha_human_plus_llm"])]
ys = np.arange(len(kd))[::-1]
axes[1].barh(ys + 0.18, [k[1] for k in kd], height=0.34, color=HUMAN, label="Humans only")
axes[1].barh(ys - 0.18, [k[2] for k in kd], height=0.34, color=COL["B4"], label="Humans + judge")
axes[1].axvline(0.667, color=INK2, ls="--", lw=0.8)
axes[1].text(0.68, ys[0] + 0.45, "0.667", fontsize=7, color=INK2)
axes[1].axvline(0, color=INK2, lw=0.6)
axes[1].set_yticks(ys, [k[0] for k in kd])
axes[1].set_xlim(-0.15, 0.95)
axes[1].set_title("Krippendorff's α (interval)", fontsize=9, loc="left", color=INK)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2, fontsize=7)
axes[1].grid(axis="y", visible=False)
fig.subplots_adjust(wspace=0.75)
save(fig, "rq3_turn")

# --- 13. RQ3: round/topic agreement on full transcripts ---------------------------
rows = [("Engagement depth", rt["round"]["engagement_depth"]), ("Stance integrity", rt["round"]["stance_integrity"]),
        ("Factual consistency", rt["round"]["factual_consistency"]), ("Overall coherence", rt["topic"]["overall_coherence"]),
        ("Position drift", rt["topic"]["position_drift"])]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.1))
ys = np.arange(len(rows))[::-1]
axes[0].barh(ys + 0.18, [r["within_1_pct"] for _, r in rows], height=0.34, color=COL["B4"], label="Judge vs human")
axes[0].barh(ys - 0.18, [r["human_ceiling_within_1_pct"] for _, r in rows], height=0.34, color=HUMAN, label="Human vs human")
axes[0].set_yticks(ys, [n for n, _ in rows])
axes[0].set_xlim(80, 101)
axes[0].set_xlabel("Within ±1 point (%)")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=2, fontsize=7)
axes[0].grid(axis="y", visible=False)
axes[0].set_title("Agreement", fontsize=9, loc="left", color=INK)
for y, (_, r) in zip(ys, rows):
    axes[1].plot([r["human_mean"], r["llm_mean"]], [y, y], color=GRID, lw=2.5)
    axes[1].scatter(r["human_mean"], y, color=HUMAN, s=32, zorder=3, label="Human mean" if y == ys[0] else None)
    axes[1].scatter(r["llm_mean"], y, color=COL["B4"], s=32, zorder=3, label="Judge mean" if y == ys[0] else None)
axes[1].set_yticks(ys, ["" for _ in rows])
axes[1].set_xlim(3.8, 5.1)
axes[1].set_xlabel("Mean score (0–5)")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7)
axes[1].grid(axis="y", visible=False)
axes[1].set_title("Score level (ceiling effect)", fontsize=9, loc="left", color=INK)
save(fig, "rq3_round_topic")

# --- 14. Over-flagging calibration ---------------------------------------------------
fig, ax = plt.subplots(figsize=(W * 0.62, 2.1))
series = [("Before · climate", [62.5, 100, 87.5], "#8a8984", "--"),
          ("After · climate", [50, 62.5, 50], COL["B4"], "-"),
          ("After · economy", [50, 55.6, 37.5], COL["B2"], "-")]
for name, v, c, ls in series:
    ax.plot([1, 2, 3], v, color=c, ls=ls, lw=1.8, marker="o", ms=4.5, markeredgecolor="white", markeredgewidth=0.8)
    ax.text(3.08, v[-1], name, va="center", fontsize=7.5)
ax.axhline(66.9, color=INK2, lw=0.8, ls=":")
ax.text(1.0, 69, "human flag rate 66.9%", fontsize=7, color=INK2)
ax.set_xticks([1, 2, 3], ["R1", "R2", "R3"])
ax.set_xlim(0.85, 3.9)
ax.set_ylim(20, 105)
ax.set_ylabel("Turns flagged unsupported (%)")
ax.grid(axis="x", visible=False)
save(fig, "flag_calibration")

# --- 15. External baseline ------------------------------------------------------------
ex = S["external"]["metrics"]
mets = [("factual_grounding", "Factual grounding"), ("argument_quality", "Argument quality"),
        ("factual_consistency_round", "Round factual consistency"), ("stance_integrity_round", "Round stance integrity"),
        ("engagement_depth_round", "Engagement depth")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [2.2, 1]})
ys = np.arange(len(mets))[::-1]
for y, (k, lab) in zip(ys, mets):
    vals = [ex[k]["B1"], ex[k]["EXT"], ex[k]["B4"]]
    axes[0].plot([min(vals), max(vals)], [y, y], color=GRID, lw=2.5, zorder=1)
    for v, c, n in zip(vals, [COL["B1"], COL["EXT"], COL["B4"]], ["B1", "EXT", "B4"]):
        axes[0].scatter(v, y, color=c, s=34, zorder=3, label=n if y == ys[0] else None)
axes[0].set_yticks(ys, [l for _, l in mets])
axes[0].set_xlabel("Debate-level mean (0–5)")
axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
axes[0].grid(axis="y", visible=False)
fv = [ex["fallacy_count"]["B1"], ex["fallacy_count"]["EXT"], ex["fallacy_count"]["B4"]]
axes[1].bar(range(3), fv, color=[COL["B1"], COL["EXT"], COL["B4"]], width=0.6, edgecolor="white")
for i, v in enumerate(fv):
    axes[1].text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=7.5)
axes[1].set_xticks(range(3), ["B1", "EXT", "B4"])
axes[1].set_title("Fallacies / turn", fontsize=9, loc="left", color=INK)
axes[1].grid(axis="x", visible=False)
save(fig, "external_baseline")

# --- 16. RAG corpus composition --------------------------------------------------------
chunks = [("Green", 375), ("Democratic", 240), ("Constitution", 220), ("Libertarian", 198), ("Republican", 159),
          ("Shared · climate", 50), ("Shared · economy", 26), ("Shared · immigration", 26)]
fig, ax = plt.subplots(figsize=(W * 0.7, 2.1))
ys = np.arange(len(chunks))[::-1]
ax.barh(ys, [c for _, c in chunks], color=[COL["B4"]] * 5 + [COL["B3"]] * 3, height=0.6, edgecolor="white")
for y, (_, c) in zip(ys, chunks):
    ax.text(c + 4, y, str(c), va="center", fontsize=7.5)
ax.set_yticks(ys, [n for n, _ in chunks])
ax.set_xlabel("Indexed chunks (total 1,294)")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 420)
save(fig, "rag_corpus")

print("figures written:", sorted(p.name for p in FIG.glob("*.pdf")))
