"""
thesis/scripts/summarize_model_comparison.py

Summarises the model-selection benchmark (model_comparison.py outputs) into
thesis/data/model_comparison/summary.json and prints one table per role.
Run from the project root:  venv/bin/python thesis/scripts/summarize_model_comparison.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "thesis" / "scripts"))
from model_comparison import load_items  # noqa: E402

D = ROOT / "thesis" / "data" / "model_comparison"
items = {i["key"]: i for i in load_items()}


def kappa(a, b):
    a, b = np.array(a, bool), np.array(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def human_flag(values, yes):
    v = [x.strip().lower() for x in values]
    return sum(1 for x in v if yes(x)) > len(v) / 2 if v else False


def log_count(role, model, needle):
    p = D / "logs" / f"{role}__{model.replace('/', '_')}.log"
    return open(p).read().count(needle) if p.exists() else 0


out = {"judge": {}, "moderator": {}, "agent": {}}
for f in sorted(D.glob("*.json")):
    if f.name == "summary.json":
        continue
    d = json.load(open(f))
    role, model, recs = d["role"], d["model"], d["records"]
    if role == "judge":
        row = {"n": len(recs)}
        for fld, hk in [("aq", "h_aq"), ("fg", "h_fg")]:
            within, errs, js, hs = [], [], [], []
            fails = 0
            for r in recs:
                h = items[r["key"]][hk]
                if r.get(fld) is None:
                    fails += 1
                    continue
                if not h:
                    continue
                within += [abs(r[fld] - x) <= 1 for x in h]
                errs.append(abs(r[fld] - np.mean(h)))
                js.append(r[fld]); hs.append(np.mean(h))
            row[f"{fld}_within1"] = round(100 * np.mean(within), 1)
            row[f"{fld}_mae"] = round(float(np.mean(errs)), 2)
            row[f"{fld}_rho"] = round(float(stats.spearmanr(js, hs).statistic), 2) if len(set(js)) > 1 else None
            row[f"{fld}_fail"] = fails
        fa = [(r["fallacy_count"] > 0, human_flag(items[r["key"]]["h_fallacy"], lambda x: x not in ("none", "", "nan", "na")))
              for r in recs if r.get("fallacy_count") is not None]
        row["fallacy_agree"] = round(100 * np.mean([a == b for a, b in fa]), 1) if fa else None
        secs = [r.get(k) for r in recs for k in ("aq_sec", "fg_sec", "fal_sec") if r.get(k) is not None]
        row["sec_per_call"] = round(float(np.median(secs)), 1)
        row["fail_total"] = sum(1 for r in recs for k in ("aq_ok", "fg_ok", "fal_ok") if r.get(k) is False)
        row["rate_limited"] = log_count(role, model, "429")
        out["judge"][model] = row
    elif role == "moderator":
        ok = [r for r in recs if r.get("ok")]
        hu = [human_flag(items[r["key"]]["h_unsupported"], lambda x: x == "yes") for r in ok]
        hf = [human_flag(items[r["key"]]["h_fallacy"], lambda x: x not in ("none", "", "nan", "na")) for r in ok]
        mu = [r["unsupported"] for r in ok]
        mf = [r["fallacy"] for r in ok]
        out["moderator"][model] = {
            "n": len(recs), "ok": len(ok),
            "unsupported_agree": round(100 * np.mean([a == b for a, b in zip(hu, mu)]), 1),
            "unsupported_kappa": round(kappa(hu, mu), 2),
            "unsupported_rate": round(100 * np.mean(mu), 1), "human_unsupported_rate": round(100 * np.mean(hu), 1),
            "fallacy_agree": round(100 * np.mean([a == b for a, b in zip(hf, mf)]), 1),
            "fallacy_rate": round(100 * np.mean(mf), 1),
            "sec_median": round(float(np.median([r["sec"] for r in recs])), 1),
            "empty_retries": log_count(role, model, "empty content"),
        }
    else:
        good = [r for r in recs if not r.get("empty")]
        out["agent"][model] = {
            "n": len(recs), "empty": sum(1 for r in recs if r.get("empty")),
            "sec_median": round(float(np.median([r["gen_sec"] for r in recs])), 1),
            "words_mean": round(float(np.mean([r["words"] for r in good])), 0),
            "in_word_range": round(100 * np.mean([80 <= r["words"] <= 120 for r in good]), 0),
            "aq": round(float(np.mean([r["aq"] for r in good if r.get("aq") is not None])), 2),
            "fg": round(float(np.mean([r["fg"] for r in good if r.get("fg") is not None])), 2),
            "fallacies": round(float(np.mean([r["fallacy_count"] for r in good if r.get("fallacy_count") is not None])), 2),
        }

json.dump(out, open(D / "summary.json", "w"), indent=1)
for role, rows in out.items():
    print("==", role)
    for m, r in rows.items():
        print(f"  {m:40s} {r}")
