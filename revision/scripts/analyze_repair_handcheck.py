"""
revision/scripts/analyze_repair_handcheck.py  (supervisor ch.6 item 1: "92% resolved" is the moderator's own verdict)
Hand check of 50 random B4 repairs (moderator verdict hidden) vs the moderator's verdict.
Reads results/repair_handcheck/sheet.numbers (or sheet_filled.csv) + key.csv.
Writes results/repair_handcheck/handcheck_results.json
"""
import json
from pathlib import Path
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "revision/results/repair_handcheck"
try:
    from numbers_parser import Document
    rows = Document(D / "sheet.numbers").sheets[0].tables[0].rows(values_only=True)
    S = pd.DataFrame(rows[1:], columns=rows[0])
except Exception:  # noqa: BLE001
    S = pd.read_csv(D / "sheet_filled.csv")
S.to_csv(D / "sheet_filled.csv", index=False)
S = S.rename(columns={"flaw_fixed (yes/partly/no)": "fixed", "new_problem_introduced (yes/no)": "newprob"})
norm = {"y": "yes", "yes": "yes", "p": "partly", "partly": "partly", "n": "no", "no": "no"}
S["fixed"] = S.fixed.astype(str).str.strip().str.lower().map(norm)
S["newprob"] = S.newprob.astype(str).str.strip().str.lower().map(norm)
K = pd.read_csv(D / "key.csv")
M = S.merge(K, on=["item", "agent"])
assert len(M) == 50 and M.fixed.notna().all() and M.newprob.notna().all()
M["mod_accept"] = M.moderator_verdict == "accepted"
M["human_fixed"] = M.fixed == "yes"
M["human_fixed_or_partly"] = M.fixed != "no"
n = len(M)
def pct(x): return round(100 * x.mean(), 1)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
out = {"n": n,
       "human_fixed": M.fixed.value_counts().to_dict(),
       "human_fixed_yes_pct": pct(M.human_fixed), "human_fixed_yes_ci95": wilson(int(M.human_fixed.sum()), n),
       "human_fixed_or_partly_pct": pct(M.human_fixed_or_partly),
       "new_problem_pct": pct(M.newprob == "yes"), "new_problem_ci95": wilson(int((M.newprob == "yes").sum()), n),
       "fixed_and_no_new_problem_pct": pct(M.human_fixed & (M.newprob == "no")),
       "moderator_verdicts": M.moderator_verdict.value_counts().to_dict(),
       "moderator_accept_pct": pct(M.mod_accept),
       "crosstab_moderator_x_human": pd.crosstab(M.moderator_verdict, M.fixed).to_dict(orient="index"),
       "agreement_accept_vs_fixed_pct": pct(M.mod_accept == M.human_fixed),
       "agreement_accept_vs_fixed_or_partly_pct": pct(M.mod_accept == M.human_fixed_or_partly),
       "human_fixed_among_moderator_accepted_pct": pct(M[M.mod_accept].human_fixed),
       "human_fixed_among_moderator_rejected_pct": pct(M[~M.mod_accept].human_fixed),
       "fisher_p_accept_vs_fixed": round(float(stats.fisher_exact(pd.crosstab(M.mod_accept, M.human_fixed)).pvalue), 3)
       if M.mod_accept.nunique() == 2 and M.human_fixed.nunique() == 2 else None,
       "by_agent_model": {m: {"n": int(len(g)), "fixed_yes_pct": pct(g.human_fixed), "new_problem_pct": pct(g.newprob == "yes")}
                          for m, g in M.groupby("agent_model")},
       "items_not_fixed": M[M.fixed == "no"][["item", "agent", "agent_model", "moderator_verdict", "newprob"]].to_dict(orient="records"),
       "items_new_problem": M[M.newprob == "yes"][["item", "agent", "agent_model", "moderator_verdict", "fixed"]].to_dict(orient="records")}
json.dump(out, open(D / "handcheck_results.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
