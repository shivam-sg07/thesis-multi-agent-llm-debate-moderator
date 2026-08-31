"""
config/judge_config.py

Judge model configuration. Uses the ScaDS.AI (OpenAI-compatible) endpoint, same
provider as settings.py.

Self-contained like rag_config.py: reads its own .env, doesn't import from
settings.py, so it works regardless of how you invoke scripts (module vs
standalone) or restructure imports later.
"""

from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
TRENDS_DIR = DATA_ROOT / "trends"

# --- Judge model / endpoint settings (ScaDS.AI) ---
# Reverted from Groq on 2026-08-20 (Groq paid tier not yet available).
AI_TOKEN = os.getenv("AI_TOKEN")
BASE_URL = "https://llm.scads.ai/v1"

# QUALITY CONFIG (restored 2026-08-23): a strong non-reasoning instruct judge.
JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
# JUDGE_MODEL = "google/gemma-4-26B-A4B-it"  # <- fast throwaway-test judge
# JUDGE_MODEL = "openai/gpt-oss-120b"        # stronger/independent judge alternative

JUDGE_TEMPERATURE = 0.0
MAX_TOKENS_JUDGE = 1500  # generous headroom for the CoT-per-check + JSON verdict

# --- Groq (paid), kept for easy switch-back when available ---
# AI_TOKEN = os.getenv("GROQ_TOKEN")
# BASE_URL = "https://api.groq.com/openai/v1"
# JUDGE_MODEL = "openai/gpt-oss-120b"

# --- Fallacy taxonomy (fixed, restricted set per exposé feedback) ---
# NOTE: "unsupported_causal_claim" was intentionally removed from this list.
# A causal claim with no evidence is really an *unsupported claim*, and having it
# as BOTH a fallacy type and a separate unsupported-claim check produced
# duplicated / contradictory readouts (e.g. "Fallacy: unsupported_causal_claim"
# alongside "Unsupported claim: no"). Causal leaps are now caught solely by the
# unsupported-claim check in ModeratorAgent.diagnose_turn.
# Shared taxonomy used by BOTH the live moderator and the offline judge
# (evaluation/rubrics.FALLACY_TAXONOMY mirrors this exact set). Kept deliberately
# small: the four that actually occur in these debates AND that an LLM can flag
# reliably. Causal leaps stay under the unsupported-claim check (not a fallacy).
FALLACY_TYPES = [
    "strawman",
    "false_dilemma",
    "hasty_generalization",
    "cherry_picking",
    "none",
]

TOPICS = ["climate_energy", "immigration"]
