"""Turn text into vectors with a local embedding model (FastEmbed, no API key)."""
from pathlib import Path

from fastembed import TextEmbedding


class Embedder:
    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self.dimension = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # passage_embed = the "document side" of the model.
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed adds the instruction prefix BGE models expect for questions,
        # so queries land in the same vector space as the stored passages.
        return next(iter(self._model.query_embed(text))).tolist()
