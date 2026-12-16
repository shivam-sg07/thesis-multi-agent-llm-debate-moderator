"""Fallacy re-scores by further judges (Qwen3.8-27B, Gemma-4-26B, DeepSeek-V4.1-Flash) of the 3,447 fresh turns of the main experiment.
Debate-level Mann-Whitney + Cliff's delta, Holm over the five fallacy comparisons, Spearman with the main (Llama) judge.
Writes revision/results/fallacy_judges.json.   venv/bin/python revision/scripts/analyze_fallacy_judges.py"""
import json, sys
from pathlib import Path
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
ROOT = Path(__file__).resolve().parents[2]
sys.argv = sys.argv[:1]
RES = ROOT / "revision/results"
BASE = ["B1", "B2", "B3", "B4"]
JUDGES = {"Qwen3.8-27B": "fallacy__Qwen_Qwen3.8-27B.jsonl", "Gemma-4-26B": "fallacy__google_gemma-4-26B-A4B-it.jsonl",
          "DeepSeek-V4.1-Flash": "fallacy__deepseek-ai_DeepSeek-V4.1-Flash.jsonl"}
PAIRS = [("B4", "B1"), ("B4", "B2"), ("B4", "B3"), ("B3", "B1"), ("B2", "B1")]
r3 = lambda x: round(float(x), 3)
def cliff(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))
llama = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
llama = llama[llama.is_repair.astype(str).str.lower() != "true"]
llama["debate"] = llama.topic_slug + "|" + llama.run_id.astype(str)
ld = llama.groupby("debate").fallacy_count.mean()
out = {}
for j, f in JUDGES.items():
    d = pd.DataFrame([json.loads(x) for x in open(RES / f) if x.strip()])
    d = d[d.ok == True].drop_duplicates("key", keep="last")  # noqa: E712
    d["debate"] = d.topic_slug + "|" + d.run_id.astype(str)
    deb = d.groupby(["condition", "debate"]).fallacy_count.mean().reset_index()
    deb["llama"] = deb.debate.map(ld)
    T = {f"{a}_vs_{b}": (cliff(deb[deb.condition == a].fallacy_count, deb[deb.condition == b].fallacy_count),
                         stats.mannwhitneyu(deb[deb.condition == a].fallacy_count, deb[deb.condition == b].fallacy_count).pvalue) for a, b in PAIRS}
    adj = multipletests([p for _, p in T.values()], method="holm")[1]
    out[j] = {"n_turns_scored": int(len(d)), "n_debates": {c: int((deb.condition == c).sum()) for c in BASE},
              "fallacies_per_turn_debate_level": {c: r3(deb[deb.condition == c].fallacy_count.mean()) for c in BASE},
              "fallacies_per_turn_pooled": {c: r3(d[d.condition == c].fallacy_count.mean()) for c in BASE},
              "tests": {k: {"delta": r3(dl), "p": r3(p), "p_holm": r3(a)} for (k, (dl, p)), a in zip(T.items(), adj)},
              "spearman_debate_level_with_llama": r3(stats.spearmanr(deb.fallacy_count, deb.llama).statistic)}
json.dump(out, open(RES / "fallacy_judges.json", "w"), indent=1)
print(json.dumps(out, indent=1))
