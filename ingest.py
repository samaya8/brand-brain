"""Load the brand docs, chunk them, embed them and store them in Qdrant.

Usage:  python ingest.py
"""
from brand_brain.config import Settings
from brand_brain.pipeline import ingest


def main() -> None:
    s = Settings()
    print(f"Docs folder : {s.docs_dir}")
    print(f"Model       : {s.embedding_model}")
    print(f"Chunking    : size={s.chunk_size} chars, overlap={s.chunk_overlap} chars")
    print(f"Qdrant      : {s.qdrant_url}  collection='{s.collection}'")
    r = ingest(s)
    print(f"\nDocuments loaded : {r.documents}")
    print(f"Chunks created   : {r.chunks}")
    print(f"Vector dimension : {r.dimension}")
    print(f"Points in Qdrant : {r.stored}")
    if r.stored != r.chunks:
        raise SystemExit("ERROR: stored point count does not match chunk count")
    print("OK: every chunk is stored as one point.")


if __name__ == "__main__":
    main()
