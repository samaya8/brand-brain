"""Day 7 pipeline: load -> chunk -> embed -> store, and search by meaning."""
from dataclasses import dataclass

from .chunking import chunk_documents
from .config import Settings
from .embeddings import Embedder
from .loader import load_documents
from .store import VectorStore


@dataclass
class IngestReport:
    documents: int
    chunks: int
    dimension: int
    stored: int


def embedding_text(chunk) -> str:
    # The title is added to the text we embed (not to the stored text), so a chunk
    # from the middle of a doc still "knows" which product or campaign it belongs to.
    return f"{chunk.metadata['title']}: {chunk.text}"


def ingest(settings: Settings, embedder: Embedder | None = None) -> IngestReport:
    docs = load_documents(settings.docs_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    embedder = embedder or Embedder(settings.embedding_model, settings.model_cache_dir)
    vectors = embedder.embed_documents([embedding_text(c) for c in chunks])

    store = VectorStore(settings.qdrant_url, settings.collection)
    store.recreate_collection(embedder.dimension)
    store.upsert_chunks(chunks, vectors)
    return IngestReport(len(docs), len(chunks), embedder.dimension, store.count())


def search(settings: Settings, query: str, top_k: int = 5, embedder: Embedder | None = None,
           labels: dict[str, str] | None = None):
    embedder = embedder or Embedder(settings.embedding_model, settings.model_cache_dir)
    store = VectorStore(settings.qdrant_url, settings.collection)
    return store.search(embedder.embed_query(query), top_k, labels)
