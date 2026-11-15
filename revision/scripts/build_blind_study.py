"""
revision/scripts/build_blind_study.py

Builds the BLIND cross-condition human rating study requested by the supervisor:
40 fresh turns, 10 per condition (B1-B4), 5 per agent model, spread over topics,
in random order. Condition cues are removed: no moderator turns, context = the
previous debater turn only, debate ids replaced by neutral codes. Judge scores
(fixed Llama judge) are stored for the later comparison but hidden in the app
(BLIND_MODE=1).

Writes
  revision/results/blind_study/blind_transcript.json  -- for the annotation app
  revision/results/blind_study/key.csv               -- item -> condition / debate / turn
Run the app locally:
  DATABASE_URL=sqlite:///revision/results/blind_study/blind.db BLIND_MODE=1 \
  TRANSCRIPT_PATH=revision/results/blind_study/blind_transcript.json PORT=5004 \
  venv/bin/python -m annotation.app
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision/results/blind_study"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261110)

scores = pd.read_csv(ROOT / "eval_out/turn_scores.csv")
scores = scores[scores.is_repair.astype(str).str.lower() != "true"]
sc = {(r.topic_slug, r.run_id, int(r.turn_num)): r for r in scores.itertuples()}

cands = []
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        model = r["_models"]["agent_model"].split("/")[-1]
        prev = None
        for rd in r["rounds"]:
            for t in rd["turns"]:
                if t["agent_name"] == "Moderator" or t.get("is_repair"):
                    continue
                k = (r["topic_slug"], f"run_{r['run_id']}", t["turn_number"])
                if prev is not None and k in sc and 60 <= len(t["content"].split()) <= 170:
                    cands.append({"condition": f"B{r['baseline']}", "topic": r["topic"], "topic_slug": r["topic_slug"],
                                  "run_id": r["run_id"], "round": rd["round_number"], "turn": t, "prev": prev,
                                  "model": model, "key": k})
                prev = t
pool = pd.DataFrame(cands)
picked = []
for c in ["B1", "B2", "B3", "B4"]:
    for m in ["Llama-3.3-70B-Instruct", "gpt-oss-120b"]:
        g = pool[(pool.condition == c) & (pool.model == m)]
        # spread over topics and debates: one turn per debate first, then fill
        g = g.sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates(["run_id", "topic_slug", "round"])
        # round-robin over topics (one debate-round at a time) for a balanced spread
        queues = {tp: list(gg.index) for tp, gg in g.groupby("topic_slug")}
        order, take = sorted(queues, key=lambda tp: rng.random()), []
        while len(take) < 5 and any(queues.values()):
            for tp in order:
                if queues[tp] and len(take) < 5:
                    take.append(queues[tp].pop(0))
        picked.append(g.loc[take])
sel = pd.concat(picked).sample(frac=1, random_state=3).reset_index(drop=True)

items, key = [], []
for i, row in sel.iterrows():
    code = f"BL{i + 1:02d}"
    t, p = row.turn, row.prev
    s = sc[row.key]
    items.append({
        "type": "turn", "debate_id": code, "topic": row.topic, "round": int(row["round"]),
        "agent": {"turn_number": i + 1, "agent_name": t["agent_name"], "is_opening": False, "content": t["content"],
                  "llm_scores": {"argument_quality": float(s.argument_quality), "factual_grounding": float(s.factual_grounding),
                                 "responsiveness": None,
                                 "fallacy": (str(s.fallacy_types).split(",")[0] if isinstance(s.fallacy_types, str) and s.fallacy_types else "none"),
                                 "unsupported_claim": None}},
        "context": [{"agent_name": p["agent_name"], "content": p["content"], "kind": "previous"}],
        "moderator": None,
    })
    key.append({"item": code, "condition": row.condition, "agent_model": row.model, "topic_slug": row.topic_slug,
                "run_id": row.run_id, "round": int(row["round"]), "turn_number": t["turn_number"], "agent": t["agent_name"],
                "llm_argument_quality": s.argument_quality, "llm_factual_grounding": s.factual_grounding,
                "llm_fallacy_count": s.fallacy_count})
json.dump({"schema_version": 5, "debate_id": "blind_cross_condition", "topic": {"name": "Mixed topics", "description": "Single debate turns from debates on immigration, climate policy and the economy."}, "items": items},
          open(OUT / "blind_transcript.json", "w"), indent=1)
pd.DataFrame(key).to_csv(OUT / "key.csv", index=False)
k = pd.DataFrame(key)
print(k.groupby(["condition", "agent_model"]).size().unstack(), "\n", k.groupby(["condition", "topic_slug"]).size().unstack())
