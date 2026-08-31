"""
evaluation/evidence_loader.py

Fallback evidence source for FACTUAL GROUNDING when a turn has no rag_chunks
attached (i.e. condition == "rag_off" transcripts). Loads all .md files for
a topic from data/trends/<topic_slug>/ and concatenates them into one block.

For rag_on transcripts, judge.py uses the turn's own rag_chunks instead --
this file is only consulted when rag_chunks is empty.
"""

from pathlib import Path
from typing import Dict

from judge_config import TRENDS_DIR, TOPICS

_EVIDENCE_CACHE: Dict[str, str] = {}


def load_topic_evidence_pack(topic_slug: str, max_chars: int = 12000) -> str:
    if topic_slug in _EVIDENCE_CACHE:
        return _EVIDENCE_CACHE[topic_slug]

    if topic_slug not in TOPICS:
        raise ValueError(f"Unknown topic_slug '{topic_slug}'. Expected one of {TOPICS}.")

    topic_dir = TRENDS_DIR / topic_slug
    if not topic_dir.exists():
        raise FileNotFoundError(f"Evidence folder not found: {topic_dir}")

    md_files = sorted(topic_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {topic_dir}")

    chunks = []
    for f in md_files:
        content = f.read_text(encoding="utf-8", errors="ignore").strip()
        chunks.append(f"### Source: {f.name}\n{content}")

    full_text = "\n\n".join(chunks)
    if len(full_text) > max_chars:
        full_text = full_text[:max_chars] + "\n\n[...evidence truncated...]"

    _EVIDENCE_CACHE[topic_slug] = full_text
    return full_text
