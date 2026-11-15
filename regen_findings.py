"""
regen_findings.py -- recompute the thesis findings numbers from whatever data
currently exists, so the findings site can be refreshed as more debates are run.

Reads:
  - eval_out/{turn,round,topic}_scores.csv   (judge scores, condition = baseline)
  - all logged debate JSONs (root, runs/, outputs/, results/)  (interventions)

Writes:
  - eval_out/findings.json   (machine-readable summary)
  - prints a human summary + the JS DATA block to paste into thesis_findings.html

Usage:  python regen_findings.py
"""
import csv, glob, json, os, statistics as st
from collections import Counter, defaultdict

OUT = "eval_out"
DIMS = ["argument_quality", "factual_grounding"]  # responsiveness folded into argument_quality


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def read_csv(name):
    path = os.path.join(OUT, name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 2) if xs else None


def main():
    F = {}

    # ---- 1. corpus + interventions from all logged run JSONs ----
    files = sorted(set(glob.glob("debate_results_*.json") + glob.glob("runs/*.json")
                       + glob.glob("outputs/*.json") + glob.glob("results/*.json")))
    runs = turns = 0
    topics = Counter(); by_baseline_runs = Counter()
    trig = Counter(); itype = Counter(); target = Counter()
    for fp in files:
        try: data = json.load(open(fp))
        except Exception: continue
        if not isinstance(data, list): data = [data]
        for tb in data:
            if not isinstance(tb, dict) or "runs" not in tb: continue
            for run in tb["runs"]:
                if "error" in run: continue
                runs += 1
                turns += run.get("total_turns", 0)
                topics[tb.get("topic", "?")] += 1
                if run.get("baseline"): by_baseline_runs[f"B{run['baseline']}"] += 1
                for mi in run.get("moderator_interventions", []) or []:
                    itype[mi.get("type", "?")] += 1
                    target[mi.get("target_agent", "all")] += 1
                    for tt in mi.get("trigger_types", []) or []: trig[tt] += 1
    F["corpus"] = {"files": len(files), "runs": runs, "turns": turns,
                   "topics": dict(topics), "runs_by_baseline": dict(by_baseline_runs)}
    F["interventions"] = {"by_trigger": dict(trig.most_common()),
                          "by_type": dict(itype.most_common()),
                          "by_target": dict(target.most_common()),
                          "total": sum(itype.values())}

    # ---- 2. baseline comparison from turn_scores (per-condition dim means) ----
    tr = read_csv("turn_scores.csv")
    def _is_rep(r): return str(r.get("is_repair", "")).lower() in ("true", "1")
    by_cond = defaultdict(lambda: defaultdict(list))          # FRESH turns only
    by_cond_round = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_party = defaultdict(lambda: defaultdict(list))
    repair_dim = defaultdict(lambda: defaultdict(list))       # repair turns, for efficacy view
    fallacy_turns = defaultdict(int); cond_n = Counter(); rep_n = Counter()
    for r in tr:
        c = r.get("condition", "?")
        if _is_rep(r):
            rep_n[c] += 1
            for d in DIMS:
                v = _num(r.get(d))
                if v is not None: repair_dim[c][d].append(v)
            continue  # repair turns excluded from the fair baseline comparison
        cond_n[c] += 1
        for d in DIMS:
            v = _num(r.get(d))
            if v is not None:
                by_cond[c][d].append(v)
                by_cond_round[c][r.get("round", "?")][d].append(v)
                by_party[r.get("agent", "?")][d].append(v)
        if int(_num(r.get("fallacy_count")) or 0) > 0: fallacy_turns[c] += 1
    F["baseline_comparison"] = {   # fresh (non-repair) turns only -> fair across baselines
        c: {"n_fresh": cond_n[c], "n_repair": rep_n[c],
            **{d: mean(by_cond[c][d]) for d in DIMS}, "fallacy_turns": fallacy_turns[c]}
        for c in sorted(set(list(by_cond) + list(rep_n)))
    }
    F["repair_vs_fresh"] = {   # shows repair turns score lower -> why they must be separated
        c: {"fresh": {d: mean(by_cond[c][d]) for d in DIMS},
            "repair": {d: mean(repair_dim[c][d]) for d in DIMS}}
        for c in sorted(repair_dim)
    }
    F["round_trajectory"] = {
        c: {rd: {d: mean(vs[d]) for d in DIMS} for rd, vs in sorted(rounds.items())}
        for c, rounds in by_cond_round.items()
    }
    F["party_profiles"] = {a: {d: mean(by_party[a][d]) for d in DIMS} for a in sorted(by_party)}

    # ---- 3. round/topic level per condition ----
    for name, keys in [("round_scores.csv", ["factual_consistency_round", "stance_integrity_round", "engagement_depth_round"]),
                       ("topic_scores.csv", ["overall_coherence_topic", "position_drift_topic"])]:
        rows = read_csv(name); agg = defaultdict(lambda: defaultdict(list))
        for r in rows:
            for k in keys:
                v = _num(r.get(k))
                if v is not None: agg[r.get("condition", "?")][k].append(v)
        F[name.replace(".csv", "")] = {c: {k: mean(vs[k]) for k in keys} for c, vs in agg.items()}

    os.makedirs(OUT, exist_ok=True)
    json.dump(F, open(os.path.join(OUT, "findings.json"), "w"), indent=2)

    # ---- human summary ----
    print("\n" + "=" * 62 + "\nFINDINGS SUMMARY\n" + "=" * 62)
    print(f"Corpus: {F['corpus']['runs']} runs, {F['corpus']['turns']} turns, "
          f"topics={F['corpus']['topics']}")
    print(f"Runs by baseline: {F['corpus']['runs_by_baseline'] or '(none tagged)'}")
    print("\nBASELINE COMPARISON — FRESH turns only (repair turns excluded for fairness):")
    bc = F["baseline_comparison"]
    if bc:
        hdr = "  cond  fresh  rep   " + "  ".join(f"{d[:4]:>5}" for d in DIMS)
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        for c, s in bc.items():
            print(f"  {c:<5} {s['n_fresh']:>4}  {s['n_repair']:>3}   " + "  ".join(
                f"{(s[d] if s[d] is not None else 0):>5.2f}" for d in DIMS))
        if len(bc) < 2:
            print("  ⚠ only one condition present -> no comparison yet. Run batch_run.py across baselines.")
        if F.get("repair_vs_fresh"):
            print("\n  Repair vs fresh (why repairs are separated) — argument_quality:")
            for c, s in F["repair_vs_fresh"].items():
                print(f"    {c}: fresh={s['fresh']['argument_quality']} repair={s['repair']['argument_quality']}")
    else:
        print("  (no turn_scores.csv yet -- run the evaluator first)")
    print(f"\nInterventions: {F['interventions']['total']} total | "
          f"triggers={F['interventions']['by_trigger']}")
    print(f"\nWrote {OUT}/findings.json")
    print("Paste-ready DATA for the site is in that JSON; ask Claude to refresh thesis_findings.html.\n")


if __name__ == "__main__":
    main()
