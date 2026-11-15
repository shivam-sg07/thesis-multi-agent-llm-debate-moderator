"""
thesis/scripts/model_comparison.py

Model-selection benchmark for the three LLM roles (debater agent, moderator,
offline judge), run against the project's own human-annotated material.

Test set: the 30 debate turns of the turn-level human study
(annotation/data/sample_transcript.json; climate b24b839d192b + economy
769c85edfb91), with the human ratings in human-annotations/turn_annotations_rows.csv.

  --role judge      candidate judge scores argument quality, factual grounding and
                    fallacies for each turn -> compared with the human ratings
  --role moderator  candidate moderator runs ModeratorAgent.diagnose_turn on each turn
                    -> fallacy / unsupported-claim flags compared with the human labels
  --role agent      candidate debater writes the next turn for each non-opening turn
                    context (same persona, debate question, rigour directive); the
                    FIXED judge (Llama-3.3-70B) then scores the generated turn

One (role, model) pair per process so module-level model globals can be patched
safely. Output: thesis/data/model_comparison/<role>__<model>.json

Run from the project root:
  venv/bin/python thesis/scripts/model_comparison.py --role judge --model openai/gpt-oss-120b
"""
import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# raw annotation exports stay local; the public repository ships anonymised copies
HA = ROOT / ("human-annotations" if (ROOT / "human-annotations").is_dir() else "human-annotations-anon")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
OUT = ROOT / "thesis" / "data" / "model_comparison"
OUT.mkdir(parents=True, exist_ok=True)
FIXED_JUDGE = "meta-llama/Llama-3.3-70B-Instruct"


def load_items():
    d = json.load(open(ROOT / "annotation/data/sample_transcript.json"))
    items = [i for i in d["items"] if i["type"] == "turn"]
    h = pd.read_csv(HA / "turn_annotations_rows.csv")
    out = []
    for it in items:
        a = it["agent"]
        rows = h[(h.debate_id == it["debate_id"]) & (h.turn_number == a["turn_number"])]
        ctx = it.get("context") or []
        ctx_text = "\n\n".join(f"[{c.get('agent_name', c.get('speaker', '?'))}]: {c.get('content', '')}" for c in ctx)
        out.append({
            "key": f"{it['debate_id']}#{a['turn_number']}",
            "debate_id": it["debate_id"], "topic": it["topic"], "round": it["round"],
            "agent": a["agent_name"], "is_opening": bool(a.get("is_opening")),
            "text": a["content"].replace("\n", " "), "context": ctx_text,
            "h_aq": [float(x) for x in rows.h_argument_quality.dropna() if str(x) not in ("NA",)],
            "h_fg": [float(x) for x in rows.h_factual_grounding.dropna() if str(x) not in ("NA",)],
            "h_fallacy": [str(x) for x in rows.h_fallacy.fillna("none")],
            "h_unsupported": [str(x) for x in rows.h_unsupported_claim.fillna("no")],
        })
    return out


def topic_descriptions():
    tree = ast.parse(open(ROOT / "main.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TOPICS":
            return {t["name"]: t["description"] for t in ast.literal_eval(node.value)}
    return {}


def graph_constant(name):
    src = open(ROOT / "debate/debate_graph.py").read()
    m = re.search(rf'^{name} = """(.*?)"""', src, re.S | re.M)
    return m.group(1) if m else ""


def run_judge(model, items):
    import judge_client as jc
    from rubrics import ARGUMENT_QUALITY, FACTUAL_GROUNDING
    jc.JUDGE_MODEL = model
    recs = []
    for it in items:
        rec = {"key": it["key"]}
        for rubric, field, ctx in [
            (ARGUMENT_QUALITY, "aq", it["text"]),
            (FACTUAL_GROUNDING, "fg", it["text"] + "\n\n(No retrieved evidence was available for this turn -- score based on "
                                                   "your own knowledge, and do not assume unverified claims are true.)"),
        ]:
            t = time.time()
            try:
                rec[field] = jc.score_rubric_metric(rubric, "DEBATE TURN", ctx)["score"]
                rec[f"{field}_ok"] = True
            except Exception as e:
                rec[field] = None
                rec[f"{field}_ok"] = False
                rec[f"{field}_err"] = str(e)[:200]
            rec[f"{field}_sec"] = round(time.time() - t, 2)
        t = time.time()
        try:
            f = jc.score_fallacies(it["text"])
            rec["fallacy_count"] = f["fallacy_count"]
            rec["fal_ok"] = True
        except Exception as e:
            rec["fallacy_count"] = None
            rec["fal_ok"] = False
            rec["fal_err"] = str(e)[:200]
        rec["fal_sec"] = round(time.time() - t, 2)
        recs.append(rec)
        print(model, "judge", it["key"], rec.get("aq"), rec.get("fg"), rec.get("fallacy_count"), flush=True)
    return recs


def run_moderator(model, items):
    import agents.moderator_agent as ma
    ma.MODERATOR_CLASSIFIER_MODEL = model
    captured = {}
    orig = ma._extract_json

    def capture(raw):
        p = orig(raw)
        captured["parsed"] = p
        return p

    ma._extract_json = capture
    mod = ma.ModeratorAgent()
    recs = []
    for it in items:
        captured.clear()
        t = time.time()
        rec = {"key": it["key"]}
        try:
            mod.diagnose_turn(it["topic"], it["agent"], it["text"], "", "", it["context"])
            p = captured.get("parsed", {})
            rec.update({
                "ok": bool(p),
                "fallacy": bool(p.get("fallacy_detected", False)),
                "fallacy_type": p.get("fallacy_type", "none"),
                "unsupported": bool(p.get("unsupported_claim_detected", False)),
                "factual_error": bool(p.get("factual_error_detected", False)),
            })
        except Exception as e:
            rec.update({"ok": False, "err": str(e)[:200]})
        rec["sec"] = round(time.time() - t, 2)
        recs.append(rec)
        print(model, "moderator", it["key"], rec, flush=True)
    return recs


AGENT_CLASSES = {
    "Republican": ("agents.republican_agent", "RepublicanAgent"),
    "Democratic": ("agents.democratic_agent", "DemocraticAgent"),
    "Libertarian": ("agents.libertarian_agent", "LibertarianAgent"),
    "Green": ("agents.green_agent", "GreenAgent"),
    "Constitution": ("agents.constitution_agent", "ConstitutionAgent"),
}


def run_agent(model, items):
    import importlib
    import agents.llm_utils as lu
    import judge_client as jc
    from rubrics import ARGUMENT_QUALITY, FACTUAL_GROUNDING
    lu.MODEL_NAME = model
    jc.JUDGE_MODEL = FIXED_JUDGE
    rigor = graph_constant("RIGOR_DIRECTIVE")
    plain = graph_constant("PLAIN_LANGUAGE_GUIDE")
    topics = topic_descriptions()
    recs = []
    for it in [i for i in items if not i["is_opening"] and i["context"]]:
        modname, cls = AGENT_CLASSES[it["agent"]]
        agent = getattr(importlib.import_module(modname), cls)()
        prompt = (
            f"Debate topic: {it['topic']}\n\nDebate so far:\n{it['context']}\n\n"
            f"DEBATE QUESTION:\n{topics.get(it['topic'], '')}\n{rigor}\n{plain}\n"
            "Respond to the debate and advance your position."
        )
        t = time.time()
        rec = {"key": it["key"], "agent": it["agent"]}
        try:
            text = agent.invoke(prompt) or ""
        except Exception as e:
            text = ""
            rec["err"] = str(e)[:200]
        rec["gen_sec"] = round(time.time() - t, 2)
        rec["text"] = text
        rec["words"] = len(text.split())
        rec["empty"] = not text.strip()
        if text.strip():
            for rubric, field in [(ARGUMENT_QUALITY, "aq"), (FACTUAL_GROUNDING, "fg")]:
                try:
                    rec[field] = jc.score_rubric_metric(rubric, "DEBATE TURN", text)["score"]
                except Exception as e:
                    rec[field] = None
            try:
                rec["fallacy_count"] = jc.score_fallacies(text)["fallacy_count"]
            except Exception:
                rec["fallacy_count"] = None
        recs.append(rec)
        print(model, "agent", it["key"], rec["gen_sec"], rec["words"], rec.get("aq"), rec.get("fg"), flush=True)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["judge", "moderator", "agent"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    items = load_items()
    fn = {"judge": run_judge, "moderator": run_moderator, "agent": run_agent}[a.role]
    t0 = time.time()
    recs = fn(a.model, items)
    slug = a.model.replace("/", "_")
    json.dump({"role": a.role, "model": a.model, "minutes": round((time.time() - t0) / 60, 1), "records": recs},
              open(OUT / f"{a.role}__{slug}.json", "w"), indent=1)
    print("DONE", a.role, a.model, f"{(time.time() - t0) / 60:.1f} min")
