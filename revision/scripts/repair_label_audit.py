"""
revision/scripts/repair_label_audit.py  (supervisor ch.3-4, p.49)

The DEFEND / REVISE / RETRACT labels reported in the thesis are the agents' own
labels. This audit asks an independent classification call what each repair
actually did, per issue:
  - actual_action: DEFEND (keeps the claim as stated, adds support)
                   REVISE (narrows, qualifies or corrects the claim)
                   RETRACT (withdraws the claim)
  - moved_to_middle: the repair softens the agent's policy position toward the
                     opponent or a compromise (e.g. "a balanced approach")
Reads the B4 debates of runs/batch_mixed_20261002_112010.json (253 repair turns).
Resume-aware: revision/results/repair_label_audit.jsonl
Summary:      revision/results/repair_label_audit.json

  venv/bin/python revision/scripts/repair_label_audit.py [--model meta-llama/Llama-3.3-70B-Instruct]
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
import openai  # noqa: E402

import config.settings as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
OUT = ROOT / "revision/results/repair_label_audit.jsonl"
SUM = ROOT / "revision/results/repair_label_audit.json"
client = openai.OpenAI(base_url=S.BASE_URL, api_key=S.AI_TOKEN)

PROMPT = """You audit one repair step in a political debate between AI agents.
A moderator flagged problems in an agent's turn. The agent then wrote a repair and
labelled each issue DEFEND, REVISE or RETRACT. Judge what the repair ACTUALLY did,
ignoring the label the agent gave itself.

Definitions (per issue):
- DEFEND: keeps the flagged claim as stated (same strength and scope) and adds support.
- REVISE: keeps a version of the claim but narrows, qualifies or corrects it.
- RETRACT: withdraws the flagged claim.
Also judge, per issue, moved_to_middle: true if the repair softens the agent's POLICY
POSITION toward the opponent or a compromise (e.g. switching to "a balanced approach",
conceding the other side's policy), false if the policy position stays where it was.

ORIGINAL TURN ({agent}):
{turn}

MODERATOR CRITIQUE:
{critique}

REPAIR ({agent}):
{repair}

Return only JSON:
{{"issues": [{{"self_label": "DEFEND|REVISE|RETRACT|NONE", "actual_action": "DEFEND|REVISE|RETRACT", "moved_to_middle": true|false, "reason": "<one short sentence>"}}]}}
One entry per issue the repair addresses, in order."""


def items():
    b = json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json"))
    for blk in b:
        for r in blk["runs"]:
            if r["baseline"] != 4:
                continue
            turns = [t for rd in r["rounds"] for t in rd["turns"]]
            for i, t in enumerate(turns):
                if not t.get("is_repair"):
                    continue
                crit = next((x for x in reversed(turns[:i]) if x["agent_name"] == "Moderator"), None)
                orig = next((x for x in reversed(turns[:i]) if x["agent_name"] == t["agent_name"] and not x.get("is_repair")), None)
                if not crit or not orig:
                    continue
                yield {"key": f"{r['topic_slug']}|{r['run_id']}|{t['turn_number']}", "topic": r["topic_slug"], "run_id": r["run_id"],
                       "agent": t["agent_name"], "agent_model": r["_models"]["agent_model"].split("/")[-1],
                       "turn": orig["content"], "critique": crit["content"], "repair": t["content"]}


def call(it):
    msg = PROMPT.format(agent=it["agent"], turn=it["turn"], critique=it["critique"], repair=it["repair"])
    for attempt in range(6):
        try:
            r = client.chat.completions.create(model=a.model, temperature=0, max_tokens=800,
                                               messages=[{"role": "user", "content": msg}])
            txt = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            res = json.loads(m.group(0))
            return {k: it[k] for k in ("key", "topic", "run_id", "agent", "agent_model")} | {"issues": res["issues"], "ok": True}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(60 if "429" in err else 3)
    return {"key": it["key"], "ok": False, "error": err[:200]}


done = set()
if OUT.exists():
    for line in open(OUT):
        try:
            d = json.loads(line)
            if d.get("ok"):
                done.add(d["key"])
        except Exception:  # noqa: BLE001
            pass
todo = [it for it in items() if it["key"] not in done]
print(f"{len(done)} done, {len(todo)} to do", flush=True)
with ThreadPoolExecutor(a.workers) as ex, open(OUT, "a") as f:
    for res in ex.map(call, todo):
        f.write(json.dumps(res) + "\n"); f.flush()
        print(res["key"], res.get("ok"), flush=True)

# ---- summary ----
recs = {}
for line in open(OUT):
    d = json.loads(line)
    if d.get("ok"):
        recs[d["key"]] = d
iss = [dict(i, agent_model=r["agent_model"]) for r in recs.values() for i in r["issues"]]
norm = lambda x: str(x or "").upper().strip()
lab = [i for i in iss if norm(i.get("self_label")) in ("DEFEND", "REVISE", "RETRACT")]
out = {"repair_turns": len(recs), "issues": len(iss), "issues_with_self_label": len(lab),
       "label_matches_action_pct": round(100 * sum(norm(i["self_label"]) == norm(i["actual_action"]) for i in lab) / max(1, len(lab)), 1),
       "confusion_self_to_actual": {s: {t: sum(1 for i in lab if norm(i["self_label"]) == s and norm(i["actual_action"]) == t)
                                        for t in ("DEFEND", "REVISE", "RETRACT")} for s in ("DEFEND", "REVISE", "RETRACT")},
       "actual_action_pct": {t: round(100 * sum(norm(i["actual_action"]) == t for i in iss) / max(1, len(iss)), 1) for t in ("DEFEND", "REVISE", "RETRACT")},
       "moved_to_middle_pct": round(100 * sum(bool(i.get("moved_to_middle")) for i in iss) / max(1, len(iss)), 1),
       "moved_to_middle_by_self_label_pct": {s: round(100 * sum(bool(i.get("moved_to_middle")) for i in lab if norm(i["self_label"]) == s) /
                                                      max(1, sum(norm(i["self_label"]) == s for i in lab)), 1) for s in ("DEFEND", "REVISE", "RETRACT")},
       "by_agent_model": {m: {"issues": sum(i["agent_model"] == m for i in iss),
                              "label_match_pct": round(100 * sum(norm(i["self_label"]) == norm(i["actual_action"]) for i in lab if i["agent_model"] == m) /
                                                       max(1, sum(i["agent_model"] == m for i in lab)), 1),
                              "moved_to_middle_pct": round(100 * sum(bool(i.get("moved_to_middle")) for i in iss if i["agent_model"] == m) /
                                                           max(1, sum(i["agent_model"] == m for i in iss)), 1)}
                          for m in sorted({i["agent_model"] for i in iss})},
       "classifier": a.model}
json.dump(out, open(SUM, "w"), indent=1)
print(json.dumps(out, indent=1))
