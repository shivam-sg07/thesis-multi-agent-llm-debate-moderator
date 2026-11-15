"""
revision/scripts/challenge_audit.py  (supervisor ch.3-4, p.18)

1. How often does the string-matching challenge rule fire on a word that is NOT a
   reference to the party agent (e.g. "the greenhouse", "the green transition",
   "democratic institutions", "undemocratic", "a republican form of government")?
2. Did such false challenges change who spoke next?
3. Speaking share per party per condition (fresh turns, repairs excluded).
Reads runs/batch_mixed_20261002_112010.json. Writes revision/results/challenge_audit.json
"""
import json, re, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALIASES = {  # exactly as in debate/debate_graph.py AGENT_ALIASES
    "Republican": ["republican", "republicans", "the gop"],
    "Democratic": ["democratic", "democrat", "democrats"],
    "Libertarian": ["libertarian", "libertarians"],
    "Green": ["green agent", "the green", "green party", "greens"],
    "Constitution": ["constitution agent", "constitution party", "the constitution party", "constitutionalist"],
}
# a genuine reference = the party named as a party/agent (capitalised, not a generic phrase)
GENUINE = {
    "Republican": r"\b(Republicans?|GOP)\b(?!\s+form)",
    "Democratic": r"\b(Democrats?|Democratic)\b(?!\s+(process|processes|institutions?|values?|norms?|accountability|oversight|deliberation|legitimacy|principles?|society|governance|debate|control))",
    "Libertarian": r"\bLibertarians?\b(?!\s+(think|policy\s+think))",
    "Green": r"\b(Green\s+(agent|Party|party)|[Tt]he Green\b(?!\s+(New|house|economy|transition|energy|jobs?|revolution|industrial|technolog))|Greens)\b",
    "Constitution": r"\b(Constitution\s+(agent|Party|party)|Constitutionalists?)\b",
}

def hits(text, speaker):
    low = text.lower(); out = {}
    for a, al in ALIASES.items():
        if a == speaker: continue
        if any(x in low for x in al):
            out[a] = bool(re.search(GENUINE[a], text))
    return out

b = json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json"))
flag = collections.Counter(); generic_only = collections.Counter(); generic_examples = collections.defaultdict(list)
speak = collections.defaultdict(collections.Counter)
next_by_generic = collections.Counter(); next_total = collections.Counter()
for blk in b:
    for r in blk["runs"]:
        c = f"B{r['baseline']}"
        turns = [t for rd in r["rounds"] for t in rd["turns"]]
        fresh = [t for t in turns if not t.get("is_repair") and t["agent_name"] in ALIASES]
        for t in fresh: speak[c][t["agent_name"]] += 1
        for i, t in enumerate(fresh):
            h = hits(t["content"], t["agent_name"])
            for a, genuine in h.items():
                flag[(c, a)] += 1
                if not genuine:
                    generic_only[(c, a)] += 1
                    m = re.search(r".{0,30}(" + "|".join(re.escape(x) for x in ALIASES[a]) + r").{0,30}", t["content"], re.I)
                    if m and len(generic_examples[a]) < 6: generic_examples[a].append(m.group(0))
            if i + 1 < len(fresh):
                nxt = fresh[i + 1]["agent_name"]; next_total[c] += 1
                if nxt in h and not h[nxt]: next_by_generic[c] += 1

conds = ["B1", "B2", "B3", "B4"]; parties = list(ALIASES)
out = {"challenge_flags": {}, "speaking_share_pct": {}, "next_speaker_after_generic_only_flag": {}}
for c in conds:
    out["challenge_flags"][c] = {a: {"flags": flag[(c, a)], "generic_only": generic_only[(c, a)],
                                     "generic_pct": round(100 * generic_only[(c, a)] / flag[(c, a)], 1) if flag[(c, a)] else None} for a in parties}
    tot = sum(speak[c].values())
    out["speaking_share_pct"][c] = {a: round(100 * speak[c][a] / tot, 1) for a in parties} | {"n_fresh_turns": tot}
    out["next_speaker_after_generic_only_flag"][c] = {"turns": next_by_generic[c], "of": next_total[c],
                                                     "pct": round(100 * next_by_generic[c] / next_total[c], 1)}
allf = sum(flag.values()); allg = sum(generic_only.values())
out["overall"] = {"flags": allf, "generic_only": allg, "generic_pct": round(100 * allg / allf, 1),
                  "next_speaker_after_generic_only_flag": sum(next_by_generic.values()), "of_turns": sum(next_total.values())}
out["generic_examples"] = generic_examples
json.dump(out, open(ROOT / "revision/results/challenge_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
