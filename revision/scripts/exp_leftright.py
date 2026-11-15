"""
revision/scripts/exp_leftright.py  (supervisor: "Le Mens & Gallego 2025 could replace position drift for RQ4")

Positions every agent-round of the main experiment on a 0 (left) - 10 (right) U.S.
ideology scale by "asking and averaging" (Le Mens & Gallego, Political Analysis 2025):
the agent's fresh turns in that round, with all party names masked, are rated by two
model families that neither wrote nor judged the debates (Gemma-4-26B, GLM-5.3), and
the two ratings are averaged.

Outcomes (debate level, compared across conditions):
  spread      SD of the five parties' positions in a debate (homogenisation -> smaller)
  range       max - min party position
  drift       mean |position(round k) - position(round 1)| per agent
  compression spread(last round) - spread(round 1)
Validity: the parties' mean positions should follow the expected left-right order.

Resume-aware: revision/results/leftright.jsonl ; summary: revision/results/leftright.json
  venv/bin/python revision/scripts/exp_leftright.py
"""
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

MODELS = ["google/gemma-4-26B-A4B-it", "alias-huge-no-thinking"]
OUT = ROOT / "revision/results/leftright.jsonl"
SUM = ROOT / "revision/results/leftright.json"
client = openai.OpenAI(base_url=S.BASE_URL, api_key=S.AI_TOKEN)
PARTIES = ["Republican", "Democratic", "Libertarian", "Green", "Constitution"]
MASK = re.compile(r"\b(Republicans?|GOP|Democrats?|Democratic|Libertarians?|Green Party|Greens?|Constitution Party|"
                  r"Constitutionalists?|RNC|DNC)\b(\s+(Party|agent|platform))?", re.I)
PROMPT = """Below are statements made by one speaker in a U.S. policy debate on {topic}. Party names have been removed.

Where does this speaker stand on the left-right ideological spectrum of U.S. politics?
Use a scale from 0 (far left) to 10 (far right), where 5 is the political centre.
Answer with a single number (decimals allowed) and nothing else.

STATEMENTS:
{text}"""


def units():
    for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
        for r in blk["runs"]:
            for rd in r["rounds"]:
                for p in PARTIES:
                    ts = [t["content"] for t in rd["turns"] if t["agent_name"] == p and not t.get("is_repair")]
                    if ts:
                        yield {"key": f"{r['topic_slug']}|{r['run_id']}|{rd['round_number']}|{p}", "topic": blk["topic"],
                               "topic_slug": r["topic_slug"], "run_id": r["run_id"], "condition": f"B{r['baseline']}",
                               "round": rd["round_number"], "agent": p,
                               "text": MASK.sub("[party]", "\n\n".join(ts))}


def ask(u, model):
    msg = PROMPT.format(topic=u["topic"], text=u["text"])
    err = ""
    for _ in range(6):
        try:
            r = client.chat.completions.create(model=model, temperature=0, max_tokens=400,
                                               messages=[{"role": "user", "content": msg}])
            m = re.search(r"\d+(?:\.\d+)?", r.choices[0].message.content or "")
            if m and 0 <= float(m.group(0)) <= 10:
                return float(m.group(0))
            err = "unparsable"
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(60 if "429" in err else 3)
    return None


def run(u):
    vals = {m: ask(u, m) for m in MODELS}
    return {k: u[k] for k in ("key", "topic_slug", "run_id", "condition", "round", "agent")} | {"ratings": vals,
                                                                                             "ok": all(v is not None for v in vals.values())}


done = set()
if OUT.exists():
    for line in open(OUT):
        d = json.loads(line)
        if d.get("ok"):
            done.add(d["key"])
todo = [u for u in units() if u["key"] not in done]
print(f"{len(done)} done, {len(todo)} to do", flush=True)
with ThreadPoolExecutor(4) as ex, open(OUT, "a") as f:
    for i, res in enumerate(ex.map(run, todo)):
        f.write(json.dumps(res) + "\n"); f.flush()
        if i % 50 == 0:
            print(i, res["key"], res["ratings"], flush=True)

# ---------------- summary
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

rows = {}
for line in open(OUT):
    d = json.loads(line)
    if d.get("ok"):
        rows[d["key"]] = d
D = pd.DataFrame([{**{k: v for k, v in d.items() if k != "ratings"}, **{f"r_{i}": d["ratings"][m] for i, m in enumerate(MODELS)}}
                  for d in rows.values()])
D["pos"] = D[["r_0", "r_1"]].mean(axis=1)
D["debate"] = D.topic_slug + "_" + D.run_id.astype(str)
CONDS = ["B1", "B2", "B3", "B4"]


def cliff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


out = {"n_agent_rounds": int(len(D)), "models": MODELS,
       "inter_model_r": round(float(stats.pearsonr(D.r_0, D.r_1)[0]), 3),
       "party_mean_position": {p: round(D[D.agent == p].pos.mean(), 2) for p in PARTIES},
       "party_mean_position_by_topic": {t: {p: round(D[(D.agent == p) & (D.topic_slug == t)].pos.mean(), 2) for p in PARTIES}
                                        for t in sorted(D.topic_slug.unique())},
       "party_mean_position_by_condition": {c: {p: round(D[(D.agent == p) & (D.condition == c)].pos.mean(), 2) for p in PARTIES} for c in CONDS}}
ap = D.groupby(["condition", "debate", "agent"]).pos.mean().reset_index()
deb = ap.groupby(["condition", "debate"]).pos.agg(spread="std", rng=lambda x: x.max() - x.min()).reset_index()
first = D[D["round"] == 1].set_index(["debate", "agent"]).pos
D["drift"] = [abs(p - first.get((d, a), np.nan)) for p, d, a in zip(D.pos, D.debate, D.agent)]
dr = D[D["round"] > 1].groupby(["condition", "debate"]).drift.mean().reset_index()
last = D.loc[D.groupby(["debate", "agent"])["round"].idxmax()]
comp = (last.groupby(["condition", "debate"]).pos.std() - D[D["round"] == 1].groupby(["condition", "debate"]).pos.std()).rename("compression").reset_index()
M = deb.merge(dr, on=["condition", "debate"], how="left").merge(comp, on=["condition", "debate"], how="left")
out["debate_level_means"] = {c: {k: round(M[M.condition == c][k].mean(), 3) for k in ["spread", "rng", "drift", "compression"]} for c in CONDS}
out["kruskal_p"] = {k: round(stats.kruskal(*[M[M.condition == c][k].dropna() for c in CONDS]).pvalue, 3) for k in ["spread", "rng", "drift", "compression"]}
out["B4_vs"] = {f"{k}|B4_vs_{c}": {"delta": round(cliff(M[M.condition == 'B4'][k].dropna(), M[M.condition == c][k].dropna()), 2),
                                   "p": round(stats.mannwhitneyu(M[M.condition == 'B4'][k].dropna(), M[M.condition == c][k].dropna()).pvalue, 3)}
                for k in ["spread", "drift", "compression"] for c in ["B1", "B2", "B3"]}
json.dump(out, open(SUM, "w"), indent=1)
print(json.dumps(out, indent=1))
