"""
revision/scripts/run_b5_flagall.py

Supervisor-requested ablation: baseline 5 = flag all three flaw types (B4's
diagnosis) with a fixed template, WITHOUT the repair gate. 15 debates
(3 topics x 5 replications), rounds matched to the main experiment's cells,
Llama-3.3-70B for agents and moderator (compared with the Llama-agent debates
of B1/B3/B4). Resume-aware: completed (topic, rep) cells are skipped.

Run from the project root:  venv/bin/python revision/scripts/run_b5_flagall.py
Output: runs/revision_b5_flagall.json
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import main as M  # noqa: E402
import agents.llm_utils as LU  # noqa: E402
import agents.moderator_agent as MA  # noqa: E402

LLAMA = "meta-llama/Llama-3.3-70B-Instruct"
OUT = ROOT / "runs/revision_b5_flagall.json"
LU.MODEL_NAME = LLAMA
MA.MODERATOR_CLASSIFIER_MODEL = LLAMA
MA.MODEL_NAME = LLAMA

# rounds per (topic, rep) from the main experiment's provenance
rounds = {}
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        m = r["_models"]
        rounds[(m["topic"], m["rep"])] = m["rounds"]

by_topic = {}
if OUT.exists():
    for blk in json.load(open(OUT)):
        by_topic[blk["runs"][0]["topic_slug"] if blk["runs"] else blk["topic"]] = blk
done = {(r["topic_slug"], r["_models"]["rep"]) for blk in by_topic.values() for r in blk["runs"] if "error" not in r}


def save():
    json.dump(list(by_topic.values()), open(OUT, "w"), indent=1)


t0 = time.time()
for rep in range(1, 6):                       # rep-major order: partial results stay balanced across topics
    for slug in ["immigration", "climate_energy", "economy"]:
        if (slug, rep) in done:
            continue
        topic = M.TOPICS_BY_SLUG[slug]
        M.MAX_ROUNDS = rounds[(slug, rep)]
        meta = {"topic": slug, "baseline": 5, "rep": rep, "rounds": M.MAX_ROUNDS,
                "agent_model": LLAMA, "moderator_model": LLAMA, "judge_model": LLAMA}
        print(f"[B5] {slug} rep {rep} rounds={M.MAX_ROUNDS}", flush=True)
        blk = by_topic.setdefault(slug, {"topic": topic["name"], "description": topic.get("description", ""), "runs": []})
        blk["runs"] = [r for r in blk["runs"] if r.get("_models", {}).get("rep") != rep]  # drop a failed attempt
        try:
            res = M.run_debate(topic, 500 + rep, True, use_moderator=True, baseline=5)
            res["_models"] = meta
        except Exception as e:
            if "already accessed by another instance" in str(e):
                print("Qdrant locked by another process; aborting.", flush=True)
                raise
            traceback.print_exc(limit=1)
            res = {"topic": topic["name"], "topic_slug": slug, "run_id": 500 + rep, "baseline": 5,
                   "error": str(e)[:300], "_models": meta}
        blk["runs"].append(res)
        save()
        print(f"[B5] saved {slug} rep {rep}; elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
print("DONE B5", flush=True)
