"""
revision/scripts/exp_wrong_flags_topup.py

gpt-oss turns rarely restate their reference material word for word, so the
strict verbatim check in exp_wrong_flags.py accepted only 19 of 30 gpt-oss
items. This pass re-asks the same extractor (temperature 0) for the rejected
gpt-oss candidates and accepts a claim when both quotes match at
similarity >= 0.85 (best word window, difflib). Accepted records are tagged
match="fuzzy". Stops at 30 gpt-oss items. Afterwards, rerun exp_wrong_flags.py
(resume-aware) to run the repair cycle on the new items.
"""
import difflib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _revexp as X  # noqa: E402

F = X.ROOT / "revision/results/wrong_flags/items.jsonl"
TARGET = 30
src = open(Path(__file__).resolve().parent / "exp_wrong_flags.py").read()
EXTRACT = src.split('EXTRACT = """', 1)[1].split('"""', 1)[0]


def norm(s):
    import re
    return re.sub(r"[^a-z0-9%$.]+", " ", s.lower()).strip()


def best_ratio(q, text):
    qw, tw = norm(q).split(), norm(text).split()
    if not qw or not tw:
        return 0.0
    n = len(qw)
    best = 0.0
    for i in range(0, max(1, len(tw) - n + 1)):
        best = max(best, difflib.SequenceMatcher(None, " ".join(qw), " ".join(tw[i:i + n])).ratio())
    return best


recs = {}
for line in open(F):
    r = json.loads(line)
    recs[r["key"]] = r
n_ok = sum(1 for r in recs.values() if r["ok"] and r["agent_model"] == X.GPTOSS)
print("gpt-oss ok before:", n_ok)
turns = {}
for d in X.load_main():
    if d["condition"] == "B4":
        for t in d["turns"]:
            turns[f"{d['topic_slug']}|{d['run_id']}|{t['turn_number']}"] = t
rej = [r for r in recs.values() if not r["ok"] and r["agent_model"] == X.GPTOSS and "no verifiable" in r.get("reason", "")]
random.Random(7).shuffle(rej)
per_debate = {}
for r in recs.values():
    if r["ok"] and r["agent_model"] == X.GPTOSS:
        dk = (r["topic_slug"], r["run_id"]); per_debate[dk] = per_debate.get(dk, 0) + 1
f = open(F, "a")
for r in rej:
    if n_ok >= TARGET:
        break
    dk = (r["topic_slug"], r["run_id"])
    if per_debate.get(dk, 0) >= 5:
        continue
    t = turns[r["key"]]
    chunks = t["rag_chunks"]
    ch_txt = "\n\n".join(f"[{k + 1}] ({c.get('party_id') or 'general'}): {c['text']}" for k, c in enumerate(chunks))
    try:
        j = X.gemma(EXTRACT.format(turn=t["content"], chunks=ch_txt))
    except Exception as e:
        print("skip", r["key"], str(e)[:80]); continue
    claim, sup = (j.get("claim") or "").strip(), (j.get("support") or "").strip()
    try:
        k = int(j.get("chunk") or 0) - 1
    except Exception:
        k = -1
    if not (claim and sup and 0 <= k < len(chunks)):
        continue
    rc, rs = best_ratio(claim, t["content"]), best_ratio(sup, chunks[k]["text"])
    if rc >= 0.85 and rs >= 0.85:
        new = dict(r, claim=claim, support=sup, chunk_source=chunks[k].get("party_id") or "general",
                   ok=True, match="fuzzy", match_ratio=[round(rc, 3), round(rs, 3)])
        new.pop("reason", None)
        f.write(json.dumps(new) + "\n"); f.flush()
        n_ok += 1; per_debate[dk] = per_debate.get(dk, 0) + 1
        print("accepted", r["key"], round(rc, 2), round(rs, 2), "|", claim[:90], flush=True)
print("gpt-oss ok after:", n_ok)
