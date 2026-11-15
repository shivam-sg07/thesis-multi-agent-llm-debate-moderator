"""
revision/scripts/source_check_sample.py

Builds the hand-check sample for "does the cited source exist, and does it say
that?": 60 fresh turns (15 per condition B1-B4, 5 per topic) that name a source,
drawn with a fixed seed. Gemma-4-26B (a model not used in the experiments)
extracts the single main cited source and the claim attributed to it.

Writes
  revision/results/source_check/sheet.csv  -- BLIND sheet for checking (no condition)
  revision/results/source_check/key.csv    -- item -> condition / debate / turn
Then run source_check_search.py for the automated web pre-check.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision/results/source_check"
OUT.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")
client = OpenAI(base_url="https://llm.scads.ai/v1", api_key=os.getenv("AI_TOKEN"))
EXTRACTOR = "google/gemma-4-26B-A4B-it"
rng = np.random.default_rng(20261110)

SOURCE_CUE = re.compile(r"\b(according to|report|study|data|survey|analysis|estimates?|found|finds|shows?)\b", re.I)
NAMED = re.compile(r"\b([A-Z]{2,6}|[A-Z][a-z]+ (?:Institute|Center|Centre|Foundation|Office|Bureau|Council|Agency|Administration|Department|University|Party))\b")

rows = []
for blk in json.load(open(ROOT / "runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]:
        for rd in r["rounds"]:
            for t in rd["turns"]:
                if t["agent_name"] == "Moderator" or t.get("is_repair"):
                    continue
                if SOURCE_CUE.search(t["content"]) and NAMED.search(t["content"]):
                    rows.append({"condition": f"B{r['baseline']}", "topic": r["topic_slug"], "run_id": r["run_id"],
                                 "round": rd["round_number"], "turn_number": t["turn_number"],
                                 "agent": t["agent_name"], "text": t["content"]})
pool = pd.DataFrame(rows)
sample = []
for (c, tp), g in pool.groupby(["condition", "topic"]):
    sample.append(g.sample(5, random_state=int(rng.integers(1e9))))
sample = pd.concat(sample).sample(frac=1, random_state=1).reset_index(drop=True)
sample["item"] = [f"S{i + 1:02d}" for i in range(len(sample))]

PROMPT = """Below is one turn from a political debate. Identify the SINGLE most important source the
speaker cites for a factual or statistical claim, and the exact claim attributed to it.
Return ONLY JSON: {{"source": "<source as named in the text, with year/title if given>",
"claim": "<the specific claim attributed to that source, as close to the text as possible>"}}
If no specific source is named, return {{"source": "", "claim": ""}}.

TURN:
{text}"""

out_rows = []
for _, s in sample.iterrows():
    src = clm = ""
    for _attempt in range(4):
        try:
            resp = client.chat.completions.create(model=EXTRACTOR, temperature=0.0, max_tokens=300,
                                                  messages=[{"role": "user", "content": PROMPT.format(text=s["text"])}])
            raw = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.S)
            j = json.loads(m.group(0)) if m else {}
            src, clm = j.get("source", ""), j.get("claim", "")
            break
        except Exception as e:  # transient endpoint errors
            print("retry", s["item"], str(e)[:80], flush=True)
    out_rows.append({"item": s["item"], "topic": s["topic"], "agent": s["agent"], "cited_source": src,
                     "attributed_claim": clm, "turn_text": s["text"]})
    print(s["item"], "|", src[:70], flush=True)

sheet = pd.DataFrame(out_rows)
sheet["source_exists (yes/no/unclear)"] = ""
sheet["source_says_it (yes/partly/no/cannot_verify)"] = ""
sheet["notes"] = ""
sheet.to_csv(OUT / "sheet.csv", index=False)
sample[["item", "condition", "topic", "run_id", "round", "turn_number", "agent"]].to_csv(OUT / "key.csv", index=False)
print("pool", len(pool), "sampled", len(sample))
