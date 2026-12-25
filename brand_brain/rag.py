"""Day 8 pipeline: search -> build the prompt -> generate, with the sources attached."""
from dataclasses import dataclass

from .config import Settings
from .embeddings import Embedder
from .llm import make_client, write_copy
from .pipeline import search
from .prompt import SourceDoc, build_prompt, group_sources


@dataclass
class Answer:
    request: str
    text: str                    # empty if the docs were not enough
    missing_info: str
    sources: list[SourceDoc]     # documents the copy used
    retrieved: list[SourceDoc]   # every document the LLM was shown


def prepare(settings: Settings, request: str, top_k: int | None = None,
            embedder: Embedder | None = None) -> tuple[str, list[SourceDoc]]:
    """Search and build the prompt. No LLM call, so this needs no API key."""
    if not request.strip():
        raise ValueError("the request is empty")
    hits = search(settings, request, settings.top_k if top_k is None else top_k, embedder)
    if not hits:
        raise RuntimeError("no chunks found. Run `python ingest.py` first.")
    retrieved = group_sources(hits)
    return build_prompt(request, retrieved), retrieved


def generate(settings: Settings, request: str, top_k: int | None = None,
             embedder: Embedder | None = None, client=None) -> Answer:
    client = client or make_client(settings.gemini_api_key)   # a missing key fails before the search
    prompt, retrieved = prepare(settings, request, top_k, embedder)
    draft = write_copy(client, settings.gemini_model, prompt, len(retrieved))
    # The LLM only returns numbers. File names come from our own data, so they can't be invented.
    used = set(draft.sources_used) if draft.text.strip() else set()
    return Answer(request, draft.text.strip(), draft.missing_info.strip(),
                  [s for s in retrieved if s.number in used], retrieved)
