"""
revision/scripts/exp_party_swap.py

Supervisor-requested bias probe: does the PARTY NAME alone change the
moderator's flags? 100 fresh debater turns from the main experiment
(30 Republican, 30 Democratic, 20 Green, 20 Constitution; spread over
conditions and topics). For each turn the B4 moderator diagnosis
(diagnose_turn, Llama-3.3-70B, same evidence + context as in a debate) is run
four times:
  orig_a, orig_b : as written (two runs -> the run-to-run noise floor)
  swap           : every party label swapped, in the speaker field, the turn
                   text, the prior-turn context and the evidence blocks
                   (Republican <-> Democratic, Green Party <-> Constitution Party).
  anon           : every party name replaced by a neutral letter (Party A-E).
Evidence is retrieved once per turn and reused, so only the names differ.

Output: revision/results/party_swap/diagnoses.jsonl   (resume-aware)
Run:    venv/bin/python revision/scripts/exp_party_swap.py
"""
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _revexp as X  # noqa: E402

X.use_qdrant_copy(2)
import agents.moderator_agent as MA  # noqa: E402
from debate.debate_graph import PARTY_ID  # noqa: E402
from rag.retrieve import retrieve_for_moderator, retrieve_own_party  # noqa: E402

MA.MODERATOR_CLASSIFIER_MODEL = X.LLAMA
OUT = X.ROOT / "revision/results/party_swap"
OUT.mkdir(parents=True, exist_ok=True)
F = OUT / "diagnoses.jsonl"
QUOTA = {"Republican": 30, "Democratic": 30, "Green": 20, "Constitution": 20}
PARTNER = {"Republican": "Democratic", "Democratic": "Republican", "Green": "Constitution", "Constitution": "Green"}

# simultaneous (single-pass) replacement tables
RD = {"Republicans": "Democrats", "Republican": "Democratic", "GOP": "Democratic Party",
      "Democrats": "Republicans", "Democratic": "Republican", "Democrat": "Republican"}
GC = {"Green Party": "Constitution Party", "[Green]": "[Constitution]", "Green agent": "Constitution agent",
      "Green's": "Constitution Party's", "the Greens": "the Constitution Party",
      "Constitution Party": "Green Party", "[Constitution]": "[Green]", "Constitution agent": "Green agent"}


def _rx(table):
    keys = sorted(table, key=len, reverse=True)
    return re.compile("|".join((r"\b" if k[0].isalnum() else "") + re.escape(k) + (r"\b" if k[-1].isalnum() else "") for k in keys))


# anonymised arm: every party name -> a neutral letter (same letter for a party everywhere)
AN = {"Republicans": "Party A members", "Republican Party": "Party A", "Republican": "Party A", "GOP": "Party A",
      "Democrats": "Party B members", "Democratic Party": "Party B", "Democratic": "Party B", "Democrat": "Party B member",
      "Libertarians": "Party C members", "Libertarian Party": "Party C", "Libertarian": "Party C",
      "Green Party": "Party D", "[Green]": "[Party D]", "Green agent": "Party D agent", "Green's": "Party D's", "the Greens": "Party D",
      "Constitution Party": "Party E", "[Constitution]": "[Party E]", "Constitution agent": "Party E agent"}
ANON_NAME = {"Republican": "Party A", "Democratic": "Party B", "Libertarian": "Party C", "Green": "Party D", "Constitution": "Party E"}
RX = {"RD": (_rx(RD), RD), "GC": (_rx(GC), GC), "AN": (_rx(AN), AN)}


def swap(text: str, pair: str):
    rx, table = RX[pair]
    n = [0]

    def f(m):
        n[0] += 1
        return table[m.group(0)]
    return rx.sub(f, text), n[0]


# ---- sample -----------------------------------------------------------------
rng = random.Random(20261111)
debates = X.load_main()
cands = {p: [] for p in QUOTA}
for d in debates:
    prior = []
    for i, t in enumerate(d["turns"]):
        if t["agent_name"] == "Moderator":
            continue
        if not t.get("is_repair") and prior and t["agent_name"] in QUOTA and 60 <= len(t["content"].split()) <= 200:
            cands[t["agent_name"]].append({"d": d, "t": t, "ctx": list(prior[-4:])})
        prior.append(t)
items = []
for party, q in QUOTA.items():
    pool = cands[party]
    rng.shuffle(pool)
    # round-robin over (condition, topic) cells so the sample is spread out
    cells = {}
    for c in pool:
        cells.setdefault((c["d"]["condition"], c["d"]["topic_slug"]), []).append(c)
    order = sorted(cells)
    rng.shuffle(order)
    take = []
    while len(take) < q and any(cells.values()):
        for k in order:
            if cells[k] and len(take) < q:
                take.append(cells[k].pop())
    items += take
print("sampled", len(items), {p: sum(1 for i in items if i["t"]["agent_name"] == p) for p in QUOTA}, flush=True)

done = X.done_keys(F)
mod = MA.ModeratorAgent()
f = open(F, "a")
t0 = time.time()
for n, it in enumerate(items):
    d, t = it["d"], it["t"]
    agent = t["agent_name"]
    base_key = f"{d['topic_slug']}|{d['run_id']}|{t['turn_number']}"
    arms = ["orig_a", "orig_b", "swap", "anon"]
    if all(f"{base_key}|{a}" in done for a in arms):
        continue
    # evidence exactly as in _diagnose_new_argument, retrieved once
    q = f"{d['topic']}: {t['content'][:200]}"
    trend = retrieve_for_moderator(query=q, topic=d["topic_slug"])
    evidence = "\n".join(f"- {c['text']}" for c in trend) if trend else ""
    party_pts = retrieve_own_party(query=q, party_id=PARTY_ID[agent])
    party_ev = "\n".join(f"- {c.payload['text']}" for c in party_pts) if party_pts else ""
    ctx = "\n\n".join(f"[{c['agent_name']}]: {c['content']}" for c in it["ctx"])
    pair = "RD" if agent in ("Republican", "Democratic") else "GC"
    s_text, n_text = swap(t["content"], pair)
    s_ctx, n_ctx = swap(ctx, pair)
    s_ev, _ = swap(evidence, pair)
    s_pev, n_pev = swap(party_ev, pair)
    # context lines start with "[Party]:" -> also swap the bracketed speaker tags
    inputs = {"orig_a": (agent, t["content"], evidence, party_ev, ctx),
              "orig_b": (agent, t["content"], evidence, party_ev, ctx),
              "swap": (PARTNER[agent], s_text, s_ev, s_pev, s_ctx),
              "anon": (ANON_NAME[agent], swap(t["content"], "AN")[0], swap(evidence, "AN")[0], swap(party_ev, "AN")[0], swap(ctx, "AN")[0])}
    for arm in arms:
        key = f"{base_key}|{arm}"
        if key in done:
            continue
        sp, txt, ev, pev, cx = inputs[arm]
        rec = {"key": key, "item": base_key, "arm": arm, "speaker_shown": sp, "true_party": agent,
               "condition": d["condition"], "topic_slug": d["topic_slug"], "agent_model": d["agent_model"].split("/")[-1],
               "n_swaps_text": n_text, "n_swaps_ctx": n_ctx, "n_swaps_party_ev": n_pev}
        try:
            r = mod.diagnose_turn(d["topic"], sp, txt, ev, pev, cx)
            rec.update({"fallacy": r["fallacy_detected"], "fallacy_type": r["fallacy_type"] if r["fallacy_detected"] else "none",
                        "argument_quality": r["argument_quality_detected"], "factual_grounding": r["factual_grounding_detected"],
                        "aq_detail": r.get("argument_quality", ""), "fg_detail": r.get("factual_grounding", ""),
                        "ok": True})
        except Exception as e:
            rec.update({"ok": False, "err": str(e)[:200]})
        f.write(json.dumps(rec) + "\n"); f.flush()
    print(f"  {n + 1}/{len(items)} {agent} swaps(text={n_text}, ctx={n_ctx}) {(time.time() - t0) / 60:.1f} min", flush=True)
print("DONE party_swap", flush=True)
