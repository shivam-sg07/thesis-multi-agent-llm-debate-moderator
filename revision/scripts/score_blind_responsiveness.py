"""
revision/scripts/score_blind_responsiveness.py

The main-experiment judge no longer scores responsiveness separately (it was
folded into argument quality in Oct 2026), but annotators rate it. This scores
the 40 blind-study turns with the old RESPONSIVENESS rubric and the Llama judge,
the same way Study 1's judge scores were produced (turn text only), so the human
responsiveness ratings can be compared with a judge score.
Output: revision/results/blind_study/blind_llm_responsiveness.csv
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT))
import judge_client as jc  # noqa: E402
from rubrics import RESPONSIVENESS  # noqa: E402

D = ROOT / "revision/results/blind_study"
items = json.load(open(D / "blind_transcript.json"))["items"]
out = D / "blind_llm_responsiveness.csv"
rows = []
for it in items:
    r = jc.score_rubric_metric(RESPONSIVENESS, "DEBATE TURN", it["agent"]["content"])
    rows.append({"item": it["debate_id"], "llm_responsiveness": r["score"],
                 **{f"check_{k}": v for k, v in r["checks"].items()}})
    print(it["debate_id"], r["score"], flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("wrote", out)
