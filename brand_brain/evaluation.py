"""Day 9: measure search. Hit rate = share of questions whose correct doc is in the top k chunks."""
import json
from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder
from .store import VectorStore


@dataclass(frozen=True)
class Question:
    question: str
    source: str          # file name of the one correct doc
    evidence: str        # words from that doc that answer the question
    labels: dict         # the label filter a user would pick for this question


def load_questions(path: Path) -> list[Question]:
    return [Question(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def find_rank(hits, source: str) -> int | None:
    """Position (1 = best) of the first chunk from the correct doc. None = not found."""
    return next((i for i, hit in enumerate(hits, start=1) if hit.payload["source"] == source), None)


def hit_rate(ranks: list[int | None], k: int) -> float:
    if not ranks:
        raise ValueError("no questions to score")
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def evaluate(store: VectorStore, questions: list[Question], embedder: Embedder,
             use_labels: bool, top_k: int = 5) -> list[int | None]:
    """Search once per question and return the rank of each correct doc.

    Takes an open store because connecting to Qdrant is much slower than searching it.
    """
    ranks = []
    for q in questions:
        hits = store.search(embedder.embed_query(q.question), top_k, q.labels if use_labels else None)
        ranks.append(find_rank(hits, q.source))
    return ranks
