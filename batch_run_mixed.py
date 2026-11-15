"""
batch_run_mixed.py -- the full RQ1 sweep (3 topics x 4 baselines x 5 reps = 60 debates)
with randomized model/round variation baked in for robustness. We do NOT analyze numbers
by model -- the model switching is deliberate variance, logged only for provenance.

Per the user's decisions (2026-10-02):
  - AGENTS model: random per debate from {Llama-3.3-70B, gpt-oss-120b}  (patches llm_utils.MODEL_NAME)
  - MODERATOR model: random per debate (B3/B4 only) from {Llama-3.3-70B, alias-huge-no-thinking}
      (patches moderator_agent.MODEL_NAME for phrasing + MODERATOR_CLASSIFIER_MODEL for classify)
  - ROUNDS: random 3-5, MATCHED across the 4 baselines within each (topic, rep)
  - JUDGE: FIXED (Llama-3.3-70B) -- scores stay comparable; judge runs offline in run_evaluation
  - 5 agents incl. Constitution (CLI default), RAG on
  - checkpoint: the output JSON is rewritten after EVERY debate, so a mid-run crash keeps
    all completed debates.

Output -> runs/batch_mixed_<ts>.json   (then run_evaluation.py, then regen_findings.py)

Qdrant is a single-process local store -- nothing else (web.app / another batch) may run.
"""
import json
import os
import random
import time
import traceback
from datetime import datetime

import main as M
import agents.llm_utils as LU
import agents.moderator_agent as MA

AGENT_MODELS = ["meta-llama/Llama-3.3-70B-Instruct", "openai/gpt-oss-120b"]
MOD_MODELS = ["meta-llama/Llama-3.3-70B-Instruct", "alias-huge-no-thinking"]
ROUND_CHOICES = [3, 4, 5]
FIXED_JUDGE = "meta-llama/Llama-3.3-70B-Instruct"  # kept fixed per decision (set in run_evaluation)

TOPIC_SLUGS = ["immigration", "climate_energy", "economy"]
BASELINES = [1, 2, 3, 4]
RUNS = 5
SEED = 20261002


def set_agent_model(model):
    LU.MODEL_NAME = model


def set_moderator_model(model):
    # patch both the classifier calls and the phrasing default in the moderator module
    MA.MODERATOR_CLASSIFIER_MODEL = model
    MA.MODEL_NAME = model


def main():
    random.seed(SEED)
    topics = [M.TOPICS_BY_SLUG[s] for s in TOPIC_SLUGS if s in M.TOPICS_BY_SLUG]
    total = len(topics) * len(BASELINES) * RUNS

    os.makedirs("runs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"runs/batch_mixed_{ts}.json"
    prog = f"runs/batch_mixed_{ts}.progress"

    print(f"\n{'='*72}\nMIXED BATCH: {len(topics)} topics x {len(BASELINES)} baselines x {RUNS} reps "
          f"= {total} debates\n  agents~{AGENT_MODELS}\n  moderator(B3/B4)~{MOD_MODELS}\n"
          f"  rounds~{ROUND_CHOICES} (matched across baselines per topic+rep)\n"
          f"  judge FIXED={FIXED_JUDGE} | RAG=on | seed={SEED}\n  out={out}\n{'='*72}", flush=True)

    by_topic = {}
    prov = []  # provenance rows
    done = failed = 0
    t_start = time.time()

    def checkpoint():
        with open(out, "w", encoding="utf-8") as f:
            json.dump(list(by_topic.values()), f, indent=2)
        with open(prog, "w", encoding="utf-8") as f:
            el = (time.time() - t_start) / 60
            f.write(f"{done}/{total} done, {failed} failed, {el:.1f} min elapsed\n")
            for p in prov:
                f.write(json.dumps(p) + "\n")

    for topic in topics:
        block = by_topic.setdefault(topic["slug"], {
            "topic": topic["name"], "description": topic.get("description", ""), "runs": []
        })
        for rep in range(1, RUNS + 1):
            rounds = random.choice(ROUND_CHOICES)  # MATCHED across the 4 baselines
            for baseline in BASELINES:
                done += 1
                agent_model = random.choice(AGENT_MODELS)
                mod_model = random.choice(MOD_MODELS) if baseline in (3, 4) else None
                set_agent_model(agent_model)
                if mod_model:
                    set_moderator_model(mod_model)
                M.MAX_ROUNDS = rounds  # run_debate reads this module global at call time
                tagged_run_id = baseline * 100 + rep
                meta = {"topic": topic["slug"], "baseline": baseline, "rep": rep,
                        "rounds": rounds, "agent_model": agent_model,
                        "moderator_model": mod_model, "judge_model": FIXED_JUDGE}
                print(f"\n[{done}/{total}] {topic['slug']} | B{baseline} | rep {rep} | "
                      f"rounds={rounds} | agents={agent_model.split('/')[-1]} | "
                      f"mod={(mod_model or '-').split('/')[-1]}", flush=True)
                try:
                    res = M.run_debate(topic, tagged_run_id, True,
                                       use_moderator=(baseline in (3, 4)), baseline=baseline)
                    res["_models"] = meta  # provenance (ignored by the evaluator)
                    block["runs"].append(res)
                    meta["status"] = "ok"
                except Exception as e:
                    failed += 1
                    if "already accessed by another instance" in str(e):
                        print("\n❌ Qdrant locked by another process. Aborting.", flush=True)
                        checkpoint()
                        raise
                    print(f"❌ run failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
                    traceback.print_exc(limit=1)
                    res = {"topic": topic["name"], "topic_slug": topic["slug"],
                           "run_id": tagged_run_id, "baseline": baseline, "error": str(e),
                           "_models": meta}
                    meta["status"] = "error"
                    block["runs"].append(res)
                prov.append(meta)
                checkpoint()  # save after EVERY debate

    mins = (time.time() - t_start) / 60
    print(f"\n{'='*72}\n✅ {done-failed}/{total} debates OK ({failed} failed) in {mins:.1f} min")
    print(f"Saved -> {out}")
    print(f"Next:  python evaluation/run_evaluation.py {out}")
    print(f"Then:  python regen_findings.py\n{'='*72}", flush=True)


if __name__ == "__main__":
    main()
