"""
revision/scripts/rescore.py

Resume-aware re-scoring of the 60-debate main experiment for the supervisor
feedback. Appends one JSON line per scored item, so an interrupted run
continues where it stopped.

  --task fc        round-level factual consistency WITH per-check results
  --task fc_nomod  same, but moderator turns are hidden from the judge
                   (tests whether B3/B4 flags themselves drive the checks)
  --task fallacy   turn-level fallacy check on every fresh turn
  --task eng       round-level engagement depth WITH per-check results (to drop the
                   moderator-dependent check 'moderator_intervention_used')

  --judge MODEL    judge model (default Llama-3.3-70B-Instruct)
  --conditions     optional subset, e.g. B3,B4
  --source FILE    debate JSON (default: the 60-debate sweep)

Output: revision/results/<task>__<judge>.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT))

import judge_client as jc  # noqa: E402
from loader import load_debate_results_file  # noqa: E402
from rubrics import FACTUAL_CONSISTENCY_ROUND, ENGAGEMENT_DEPTH_ROUND  # noqa: E402
from scorer import _agent_ids, _round_nums, _disputes_against, _moderator_turns_in_round, _is_moderator, score_turn, score_round  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=["fc", "fc_nomod", "eng", "fallacy", "turns_full", "rounds_full"])
ap.add_argument("--judge", default="meta-llama/Llama-3.3-70B-Instruct")
ap.add_argument("--conditions", default="")
ap.add_argument("--source", default=str(ROOT / "runs/batch_mixed_20261002_112010.json"))
ap.add_argument("--tag", default="")
ap.add_argument("--max_tokens", type=int, default=0, help="override the judge output budget (e.g. for verbose judges)")
a = ap.parse_args()
jc.JUDGE_MODEL = a.judge
if a.max_tokens:
    jc.MAX_TOKENS_JUDGE = a.max_tokens

out = ROOT / "revision/results" / f"{a.task}__{a.judge.replace('/', '_')}{a.tag}.jsonl"
done = set()
if out.exists():
    for line in open(out):
        try:
            rec = json.loads(line)
            if rec.get("ok"):
                done.add(rec["key"])  # failed items are retried on the next run
        except Exception:
            pass
conds = set(a.conditions.split(",")) if a.conditions else None
transcripts = [t for t in load_debate_results_file(a.source) if not conds or t.condition in conds]
print(f"{a.task} judge={a.judge} transcripts={len(transcripts)} already_done={len(done)}", flush=True)


def round_context(tr, agent_id, round_num, show_moderator=True):
    own = tr.agent_turns_in_round(agent_id, round_num)
    if not own:
        return None
    own_text = "\n".join(f"Turn {t.turn_num}: {t.text}" for t in sorted(own, key=lambda t: t.turn_num))
    disputes = _disputes_against(tr, agent_id, round_num)
    disputes_text = "\n".join(f"- {d.agent_id}: {d.text}" for d in disputes) or "(no disputes raised by other agents this round)"
    if show_moderator:
        mod = _moderator_turns_in_round(tr, round_num)
        moderator_text = "\n".join(f"- {m.text}" for m in mod) or "(no moderator intervention this round)"
    else:
        moderator_text = "(no moderator intervention this round)"
    return (f"AGENT {agent_id}'s TURNS THIS ROUND:\n{own_text}\n\n"
            f"CLAIMS/RESPONSES FROM OTHER AGENTS THIS ROUND (may or may not dispute the above):\n{disputes_text}\n\n"
            f"MODERATOR INTERVENTIONS THIS ROUND:\n{moderator_text}")


f = open(out, "a")
n_new = 0
t0 = time.time()
for tr in transcripts:
    if a.task in ("fc", "fc_nomod", "eng"):
        items = [(ag, rn) for ag in _agent_ids(tr) for rn in _round_nums(tr)]
        for ag, rn in items:
            key = f"{tr.topic_slug}|{tr.run_id}|{rn}|{ag}"
            if key in done:
                continue
            ctx = round_context(tr, ag, rn, show_moderator=(a.task != "fc_nomod"))
            if ctx is None:
                continue
            rec = {"key": key, "topic_slug": tr.topic_slug, "run_id": tr.run_id, "condition": tr.condition,
                   "round": rn, "agent": ag}
            try:
                r = jc.score_rubric_metric(ENGAGEMENT_DEPTH_ROUND if a.task == "eng" else FACTUAL_CONSISTENCY_ROUND,
                                           "ROUND TRANSCRIPT", ctx)
                rec.update({"score": r["score"], "checks": r["checks"], "ok": True})
            except Exception as e:
                rec.update({"ok": False, "err": str(e)[:200]})
            f.write(json.dumps(rec) + "\n"); f.flush(); n_new += 1
    elif a.task == "turns_full":
        for t in tr.turns:
            key = f"{tr.topic_slug}|{tr.run_id}|{t.turn_num}"
            if _is_moderator(t) or key in done:
                continue
            try:
                r = score_turn(tr, t)
                if r is None:
                    continue
                r.update({"key": key, "ok": True})
            except Exception as e:
                r = {"key": key, "condition": tr.condition, "ok": False, "err": str(e)[:200]}
            f.write(json.dumps(r, default=str) + "\n"); f.flush(); n_new += 1
    elif a.task == "rounds_full":
        for ag in _agent_ids(tr):
            for rn in _round_nums(tr):
                key = f"{tr.topic_slug}|{tr.run_id}|{rn}|{ag}"
                if key in done:
                    continue
                try:
                    r = score_round(tr, ag, rn)
                    if r is None:
                        continue
                    r.update({"key": key, "ok": True})
                except Exception as e:
                    r = {"key": key, "condition": tr.condition, "ok": False, "err": str(e)[:200]}
                f.write(json.dumps(r, default=str) + "\n"); f.flush(); n_new += 1
    else:
        for t in tr.turns:
            if _is_moderator(t) or t.is_repair:
                continue
            key = f"{tr.topic_slug}|{tr.run_id}|{t.turn_num}"
            if key in done:
                continue
            rec = {"key": key, "topic_slug": tr.topic_slug, "run_id": tr.run_id, "condition": tr.condition,
                   "round": t.round_num, "turn_num": t.turn_num, "agent": t.agent_id}
            try:
                r = jc.score_fallacies(t.text)
                rec.update({"fallacy_count": r["fallacy_count"], "types": [x.get("type") for x in r["fallacies"]], "ok": True})
            except Exception as e:
                rec.update({"ok": False, "err": str(e)[:200]})
            f.write(json.dumps(rec) + "\n"); f.flush(); n_new += 1
    print(f"  {tr.condition} {tr.topic_slug} {tr.run_id} done; new={n_new} elapsed={(time.time() - t0) / 60:.1f} min", flush=True)
print("DONE", a.task, a.judge, n_new, f"{(time.time() - t0) / 60:.1f} min", flush=True)
