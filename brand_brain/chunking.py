"""Split documents into overlapping chunks that keep their document's labels."""
import re
from dataclasses import dataclass

from .loader import Document


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    chunk_count: int
    metadata: dict       # copied from the parent document


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Sliding window of up to `chunk_size` characters.

    Each new chunk starts `chunk_overlap` characters before the previous one ended,
    so a sentence cut at a boundary still appears whole in one of the two chunks.
    Cuts are moved to the nearest space so words are never split.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = re.sub(r"\s+", " ", text).strip()   # one space between words
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end + 1)
            if space > start:
                end = space                        # don't cut a word in half
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = end - chunk_overlap
        if next_start <= start:                    # always move forward
            next_start = end
        else:
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1             # start on a whole word
        start = next_start
    return [c for c in chunks if c]


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks = []
    for doc in docs:
        pieces = chunk_text(doc.text, chunk_size, chunk_overlap)
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(piece, doc.source, i, len(pieces), dict(doc.metadata)))
    return chunks
