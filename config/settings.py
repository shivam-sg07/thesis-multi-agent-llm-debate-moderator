from dotenv import load_dotenv
import os

load_dotenv()

# --- Provider: ScaDS.AI (OpenAI-compatible endpoint) ---
# Reverted from Groq on 2026-08-20 (Groq paid tier not yet available). RAG
# embeddings are unaffected -- they run on a LOCAL SentenceTransformer
# (config/rag_config.py); only the chat/LLM calls go through this endpoint.
AI_TOKEN = os.getenv("AI_TOKEN")
BASE_URL = "https://llm.scads.ai/v1"

# QUALITY CONFIG (restored 2026-08-23, GLM back up): reasoning model for the debater
# agents + the moderator's text-generation calls. Its hidden reasoning phase can leave
# `content` empty on a tight budget -- the empty-content retry in guarded_debater_call
# / ModeratorAgent._chat handles that.
MODEL_NAME = "zai-org/GLM-5.2-FP8"
# MODEL_NAME = "google/gemma-4-26B-A4B-it"   # <- fast throwaway-test model (non-reasoning MoE)
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 2500

# Fast non-reasoning instruct model for the moderator's classification calls.
MODERATOR_CLASSIFIER_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
# MODERATOR_CLASSIFIER_MODEL = "google/gemma-4-26B-A4B-it"  # <- fast throwaway-test model

# --- Groq (paid, OpenAI-compatible), kept for easy switch-back when available ---
# AI_TOKEN = os.getenv("GROQ_TOKEN")
# BASE_URL = "https://api.groq.com/openai/v1"
# MODEL_NAME = "openai/gpt-oss-120b"
# MODERATOR_CLASSIFIER_MODEL = "openai/gpt-oss-120b"  # or "openai/gpt-oss-20b" for speed
