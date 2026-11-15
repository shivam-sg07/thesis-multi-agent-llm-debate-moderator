"""
revision/scripts/_revexp.py

Shared setup for the two moderator-robustness experiments (wrong flags,
party-name swap). Must be imported BEFORE anything that imports rag.retrieve:
it points the RAG layer at a private copy of the Qdrant store
(revision/qdrant_copy_<n>), so these scripts can run while another process
(e.g. the B5 debates) holds the lock on the main store.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def use_qdrant_copy(n: int):
    import config.rag_config as rc
    rc.QDRANT_PATH = str(ROOT / f"revision/qdrant_copy_{n}")


LLAMA = "meta-llama/Llama-3.3-70B-Instruct"
GPTOSS = "openai/gpt-oss-120b"
GEMMA = "google/gemma-4-26B-A4B-it"   # helper model, not used in any experiment condition
MAIN = ROOT / "runs/batch_mixed_20261002_112010.json"


def load_main():
    """All 60 main-experiment debates, flattened: list of dicts with the turn list."""
    out = []
    for blk in json.load(open(MAIN)):
        for r in blk["runs"]:
            turns = [dict(t, round=rd["round_number"]) for rd in r["rounds"] for t in rd["turns"]]
            out.append({"topic": r["topic"], "topic_slug": r["topic_slug"], "run_id": r["run_id"],
                        "condition": f"B{r['baseline']}", "agent_model": r["_models"]["agent_model"],
                        "description": blk.get("description", ""), "turns": turns})
    return out


_client = None


def gemma(prompt: str, max_tokens: int = 600) -> dict:
    """One JSON-returning call to the helper model, with retries."""
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        _client = OpenAI(base_url="https://llm.scads.ai/v1", api_key=os.getenv("AI_TOKEN"), timeout=120)
    last = None
    for attempt in range(6):
        try:
            r = _client.chat.completions.create(model=GEMMA, temperature=0.0, max_tokens=max_tokens,
                                                messages=[{"role": "user", "content": prompt}])
            raw = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                return json.loads(m.group(0))
            last = f"no json: {raw[:120]}"
        except Exception as e:
            last = str(e)[:160]
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"gemma failed: {last}")


def done_keys(path: Path) -> set:
    s = set()
    if path.exists():
        for line in open(path):
            try:
                rec = json.loads(line)
                if rec.get("ok"):
                    s.add(rec["key"])
            except Exception:
                pass
    return s
