"""
Quick sanity check -- run this after ingest.py to confirm retrieval works
and the party/topic filtering behaves as expected.
"""

from rag.retrieve import retrieve_for_agent, retrieve_for_moderator

if __name__ == "__main__":
    print("=== Republican agent, topic=immigration ===")
    for chunk in retrieve_for_agent(
        query="immigration enforcement and border security",
        party_id="republican",
        topic="immigration",
    ):
        print(
            f"[{chunk.get('party_id')} / {chunk.get('topic')}] {chunk['text'][:120]}..."
        )

    print("\n=== Moderator, topic=climate_energy ===")
    for chunk in retrieve_for_moderator(
        query="renewable energy share of electricity production",
        topic="climate_energy",
    ):
        print(
            f"[{chunk.get('party_id')} / {chunk.get('topic')}] {chunk['text'][:120]}..."
        )
