"""
Ingests every md file under data/parties/ and data/trends/ into one
Qdrant collection, tagging each chunk with its front-matter metadata
(party_id, topic, source_type, etc.).

Run this once after setup, and again any time you add/change md files.
"""

import uuid
import frontmatter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config.rag_config import (
    PARTIES_DIR,
    TRENDS_DIR,
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    EMBED_DIM,
)
from rag.chunking import chunk_markdown


def load_md_files():
    """Yields (filepath, parsed_frontmatter_post) for every .md file in scope."""
    for folder in [PARTIES_DIR, TRENDS_DIR]:
        for path in folder.rglob("*.md"):
            with open(path, encoding="utf-8") as f:
                post = frontmatter.load(f)
            yield path, post


def build_points(embed_model):
    points = []
    for path, post in load_md_files():
        metadata = dict(post.metadata)  # party_id, topic, source_type, etc.
        chunks = chunk_markdown(post.content)

        if not chunks:
            print(f"  [skip] no chunks extracted from {path}")
            continue

        vectors = embed_model.encode(chunks, show_progress_bar=False)

        for i, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
            payload = {
                **metadata,
                "file_path": str(path),
                "chunk_index": i,
                "text": chunk_text,
            }
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector.tolist(),
                    payload=payload,
                )
            )
        print(
            f"  [ok] {path.name}: {len(chunks)} chunks (party_id={metadata.get('party_id')}, topic={metadata.get('topic')})"
        )

    return points


def main():
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Reading and chunking md files...")
    points = build_points(embed_model)
    print(f"\nTotal chunks to index: {len(points)}")

    print(f"\nConnecting to local Qdrant store at: {QDRANT_PATH}")
    client = QdrantClient(path=QDRANT_PATH)

    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists -- recreating it fresh.")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"\nDone. Indexed {len(points)} chunks into '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
