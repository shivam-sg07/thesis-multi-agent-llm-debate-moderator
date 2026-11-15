"""
batch_run.py -- generate matched debates across baselines x topics x replications.

This is the data-collection harness for the core experiment (RQ1): it runs the
SAME topics under each moderation baseline (B1-B4) for N replications, and saves
everything in the format evaluation/run_evaluation.py reads.

Examples
--------
# quick smoke test: 1 run, immigration, B1 vs B4
python batch_run.py --topics immigration --baselines 1 4 --runs 1 --rounds 2

# the real sweep: all topics, all baselines, 5 runs each, 3 rounds
python batch_run.py --runs 5

Output -> runs/batch_<timestamp>.json   (then: python -m evaluation.run_evaluation runs/batch_*.json)

NOTE: the debate engine uses the local file-based Qdrant, which allows only ONE
process at a time. Stop the web app first (`pkill -f "web.app"`) or this errors
with "already accessed by another instance".
"""
import argparse
import json
import os
import time
import traceback
from datetime import datetime

import main as M  # reuse TOPICS, run_debate, MAX_ROUNDS


def parse_args():
    slugs = [t["slug"] for t in M.TOPICS]
    p = argparse.ArgumentParser(description="Batch-run debates across baselines x topics.")
    p.add_argument("--topics", nargs="+", default=slugs,
                   help=f"topic slugs (default: all -> {slugs})")
    p.add_argument("--baselines", nargs="+", type=int, default=[1, 2, 3, 4],
                   help="baselines to run (default: 1 2 3 4)")
    p.add_argument("--runs", type=int, default=2, help="replications per (topic, baseline)")
    p.add_argument("--rounds", type=int, default=5, help="rounds per debate")
    p.add_argument("--no-rag", action="store_true", help="disable RAG retrieval")
    p.add_argument("--out", default=None, help="output JSON path")
    return p.parse_args()


def main():
    args = parse_args()
    M.MAX_ROUNDS = args.rounds            # run_debate reads this module global
    use_rag = not args.no_rag
    topics = [M.TOPICS_BY_SLUG[s] for s in args.topics if s in M.TOPICS_BY_SLUG]
    unknown = [s for s in args.topics if s not in M.TOPICS_BY_SLUG]
    if unknown:
        print(f"⚠ unknown topic slugs ignored: {unknown}")
    if not topics:
        print("No valid topics. Available:", list(M.TOPICS_BY_SLUG)); return

    total = len(topics) * len(args.baselines) * args.runs
    print(f"\n{'='*70}\nBATCH: {len(topics)} topics x {len(args.baselines)} baselines "
          f"x {args.runs} runs = {total} debates | rounds={args.rounds} | RAG={'on' if use_rag else 'off'}\n{'='*70}")

    # group results by topic -> {topic, description, runs:[...]}  (evaluator format)
    by_topic = {}
    done = 0; failed = 0; t_start = time.time()
    for topic in topics:
        block = by_topic.setdefault(topic["slug"], {
            "topic": topic["name"], "description": topic.get("description", ""), "runs": []
        })
        for baseline in args.baselines:
            for run_id in range(1, args.runs + 1):
                done += 1
                # unique run id per (baseline, replication) so rows don't collide
                tagged_run_id = baseline * 100 + run_id
                print(f"\n[{done}/{total}] {topic['slug']} | B{baseline} | rep {run_id}")
                try:
                    res = M.run_debate(topic, tagged_run_id, use_rag,
                                       use_moderator=(baseline in (3, 4)), baseline=baseline)
                    block["runs"].append(res)
                except Exception as e:
                    failed += 1
                    if "already accessed by another instance" in str(e):
                        print("\n❌ Qdrant is locked by another process (the web app?). "
                              "Run `pkill -f \"web.app\"` and retry.")
                        raise
                    print(f"❌ run failed: {type(e).__name__}: {str(e)[:160]}")
                    traceback.print_exc(limit=1)
                    block["runs"].append({"topic": topic["name"], "topic_slug": topic["slug"],
                                          "run_id": tagged_run_id, "baseline": baseline, "error": str(e)})

    os.makedirs("runs", exist_ok=True)
    out = args.out or f"runs/batch_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(list(by_topic.values()), f, indent=2)

    mins = (time.time() - t_start) / 60
    print(f"\n{'='*70}\n✅ {done-failed}/{total} debates OK ({failed} failed) in {mins:.1f} min")
    print(f"Saved -> {out}")
    print(f"Next:  python evaluation/run_evaluation.py {out}")
    print(f"Then:  python regen_findings.py   (recompute the findings numbers)\n{'='*70}")


if __name__ == "__main__":
    main()
