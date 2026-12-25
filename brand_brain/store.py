"""Qdrant storage: one collection, one point per chunk (vector + payload labels)."""
import uuid

from qdrant_client import QdrantClient, models

from .chunking import Chunk

TIMEOUT_S = 30     # the client's default of 5 s is too short when Docker's disk is busy


def point_id(source: str, chunk_index: int) -> str:
    """Same file + chunk number -> same ID, so re-running ingest never duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"brand-brain/{source}#{chunk_index}"))


def label_filter(labels: dict[str, str] | None) -> models.Filter | None:
    """{"channel": "instagram"} -> keep chunks labelled "instagram" or "all".

    "all" is kept because general docs (core voice, delivery) apply to every channel and product.
    """
    if not labels:
        return None
    return models.Filter(must=[
        models.FieldCondition(key=key, match=models.MatchAny(any=[value, "all"]))
        for key, value in labels.items()
    ])


class VectorStore:
    def __init__(self, url: str, collection: str):
        self.client = QdrantClient(url=url, timeout=TIMEOUT_S)
        self.collection = collection

    def recreate_collection(self, dimension: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("every chunk needs exactly one vector")
        points = [
            models.PointStruct(
                id=point_id(c.source, c.chunk_index),
                vector=v,
                payload={
                    "text": c.text,
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "chunk_count": c.chunk_count,
                    **c.metadata,          # title, doc_type, channel, product, date
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(self, query_vector: list[float], top_k: int = 5,
               labels: dict[str, str] | None = None) -> list[models.ScoredPoint]:
        return self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=label_filter(labels),
            limit=top_k,
            with_payload=True,
        ).points
