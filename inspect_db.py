"""Look inside the Qdrant collection: config, point count and a few stored points.

Usage:  python inspect_db.py [--limit 3]
"""
import argparse
import json

from qdrant_client import QdrantClient

from brand_brain.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    s = Settings()
    client = QdrantClient(url=s.qdrant_url)
    info = client.get_collection(s.collection)
    vec = info.config.params.vectors
    print(f"Collection : {s.collection}")
    print(f"Status     : {info.status}")
    print(f"Vector size: {vec.size}   distance: {vec.distance}")
    print(f"Points     : {client.count(s.collection, exact=True).count}\n")

    points, _ = client.scroll(s.collection, limit=args.limit, with_payload=True, with_vectors=True)
    for pt in points:
        print(f"id      : {pt.id}")
        print(f"vector  : {len(pt.vector)} numbers, first 5 = {[round(x, 4) for x in pt.vector[:5]]}")
        print(f"payload : {json.dumps(pt.payload, indent=2, ensure_ascii=False)}\n")


if __name__ == "__main__":
    main()
