"""Integration tests against the real Qdrant container and the real embedding model.

Uses a separate collection ('brand_docs_test') so the real 'brand_docs' data is untouched.
Skipped automatically if Qdrant is not running (start it with: docker compose up -d).
"""
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from brand_brain.chunking import chunk_documents
from brand_brain.config import Settings
from brand_brain.embeddings import Embedder
from brand_brain.loader import load_documents
from brand_brain.pipeline import ingest, search
from brand_brain.store import point_id

BASE = Settings()
TEST = replace(BASE, collection="brand_docs_test")


def _qdrant_up() -> bool:
    try:
        QdrantClient(url=BASE.qdrant_url, timeout=2).get_collections()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _qdrant_up(), reason="Qdrant is not running")


@pytest.fixture(scope="module")
def embedder():
    return Embedder(BASE.embedding_model, BASE.model_cache_dir)


@pytest.fixture(scope="module")
def ingested(embedder):
    report = ingest(TEST, embedder)
    yield report
    QdrantClient(url=TEST.qdrant_url).delete_collection(TEST.collection)


def test_embeddings_have_consistent_dimension(embedder):
    docs = embedder.embed_documents(["Desert Cold Brew", "Saffron Latte with cardamom"])
    query = embedder.embed_query("iced coffee")
    assert embedder.dimension == 384
    assert {len(v) for v in docs} == {384}
    assert len(query) == 384


def test_every_chunk_is_stored(ingested):
    expected = len(chunk_documents(load_documents(TEST.docs_dir), TEST.chunk_size, TEST.chunk_overlap))
    assert ingested.documents == 20
    assert ingested.chunks == expected
    assert ingested.stored == expected


def test_stored_point_has_vector_and_labels(ingested):
    client = QdrantClient(url=TEST.qdrant_url)
    [pt] = client.retrieve(TEST.collection, [point_id("06_faq_desert_cold_brew.md", 0)],
                           with_payload=True, with_vectors=True)
    assert len(pt.vector) == 384
    assert pt.payload["channel"] == "website"
    assert pt.payload["product"] == "desert-cold-brew"
    assert pt.payload["date"] == "2025-03-01"
    assert "Desert Cold Brew" in pt.payload["text"]


def test_reingest_does_not_duplicate(ingested, embedder):
    again = ingest(TEST, embedder)
    assert again.stored == ingested.stored


def test_search_returns_5_best_chunks_with_scores(ingested, embedder):
    hits = search(TEST, "How long does cold brew last after opening?", 5, embedder)
    assert len(hits) == 5
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1 for s in scores)


@pytest.mark.parametrize("query,expected_source", [
    ("How long does cold brew last after opening?", "06_faq_desert_cold_brew.md"),
    ("Is the saffron real?", "07_faq_saffron_latte.md"),
    ("What emojis are allowed in Instagram captions?", "02_voice_instagram.md"),
    ("Can I return an opened bag of coffee?", "10_faq_delivery_returns.md"),
    ("How did our Ramadan campaign perform?", "14_brief_ramadan_2025.md"),
])
def test_search_finds_the_right_doc_by_meaning(ingested, embedder, query, expected_source):
    hits = search(TEST, query, 5, embedder)
    assert hits[0].payload["source"] == expected_source


def test_label_filter_removes_other_channels(ingested, embedder):
    query = "How long should a video be?"
    everything = {h.payload["channel"] for h in search(TEST, query, 41, embedder)}
    filtered = {h.payload["channel"] for h in search(TEST, query, 41, embedder, {"channel": "tiktok"})}
    assert {"instagram", "email", "website"} <= everything
    assert filtered == {"tiktok", "all"}
