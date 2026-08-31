"""
Retrieval functions implementing the decided rules:
- An agent retrieves top-K from its OWN party_id only (never another party's).
- Every agent + the moderator can also retrieve top-K from the current
  topic's shared 'trends' content (party_id == "general").
- Query text should be built as: topic + agent's own stance (extend this
  later with the opponent's last turn if you want rebuttal-aware retrieval).
"""

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from config.rag_config import (
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    TOP_K_OWN_PARTY,
    TOP_K_TRENDS,
)

_client = QdrantClient(path=QDRANT_PATH)
_embed_model = SentenceTransformer(EMBED_MODEL_NAME)


def _embed(text: str):
    return _embed_model.encode(text).tolist()


def _search(query_vector, party_id: str, topic: str | None, top_k: int):
    conditions = [FieldCondition(key="party_id", match=MatchValue(value=party_id))]
    if topic:
        conditions.append(FieldCondition(key="topic", match=MatchValue(value=topic)))

    results = _client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=Filter(must=conditions),
        limit=top_k,
    )
    return results.points


def retrieve_own_party(
    query: str, party_id: str, topic: str | None = None, top_k: int = TOP_K_OWN_PARTY
):
    """Chunks from the agent's own party folder only."""
    vector = _embed(query)
    return _search(vector, party_id=party_id, topic=topic, top_k=top_k)


def retrieve_trends(query: str, topic: str, top_k: int = TOP_K_TRENDS):
    """Shared, topic-specific background chunks -- equal access for all agents + moderator."""
    vector = _embed(query)
    return _search(vector, party_id="general", topic=topic, top_k=top_k)


def retrieve_for_agent(query: str, party_id: str, topic: str):
    """
    Combined retrieval for a debate agent's turn:
    top-3 from its own party (party_id only -- party docs aren't topic-tagged,
    they cover every topic in one document) + top-2 from the current topic's
    shared trends (party_id == "general" AND topic == current topic).
    Returns a list of payload dicts (with 'text', 'party_id', 'topic', etc.)
    """
    own = retrieve_own_party(query, party_id=party_id)  # no topic filter here
    shared = retrieve_trends(query, topic=topic)
    return [p.payload for p in own] + [p.payload for p in shared]


def retrieve_for_moderator(
    query: str, topic: str, top_k: int = TOP_K_OWN_PARTY + TOP_K_TRENDS
):
    """
    Moderator never sees party-specific content -- only shared/general
    material for the current topic.
    """
    vector = _embed(query)
    results = _search(vector, party_id="general", topic=topic, top_k=top_k)
    return [p.payload for p in results]
