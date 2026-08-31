"""
RAG-specific configuration: paths, embedding model, Qdrant settings.
Kept separate from settings.py since it's a distinct concern, but lives
in the same config/ folder.

Paths are computed relative to this file's location -- nothing here is
hardcoded to a specific machine, so this works regardless of where the
project is cloned/run.
"""

from pathlib import Path

# config/rag_config.py -> parent is config/, parent.parent is project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data"
PARTIES_DIR = DATA_ROOT / "parties"
TRENDS_DIR = DATA_ROOT / "trends"

# Local, file-based Qdrant store (no server needed) -- lives at project root
QDRANT_PATH = str(PROJECT_ROOT / "qdrant_storage")

COLLECTION_NAME = "debate_rag"

# Embedding model (small, fast, good enough for this project size)
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384  # this model's output vector size -- must match collection config

# Retrieval defaults (per the decisions made)
TOP_K_OWN_PARTY = 3
TOP_K_TRENDS = 2
