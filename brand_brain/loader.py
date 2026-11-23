"""Load Markdown brand docs and their labels (front matter)."""
from dataclasses import dataclass
from pathlib import Path

REQUIRED_LABELS = ("title", "doc_type", "channel", "product", "date")


@dataclass
class Document:
    source: str          # file name, e.g. "06_faq_desert_cold_brew.md"
    text: str            # body text without the front matter
    metadata: dict       # labels: title, doc_type, channel, product, date


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Split '---\\nkey: value\\n---\\nbody' into (labels, body)."""
    lines = raw.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("document must start with a '---' front matter block")
    try:
        end = next(i for i, line in enumerate(lines[1:], start=1) if line.strip() == "---")
    except StopIteration:
        raise ValueError("front matter block is not closed with '---'") from None

    labels = {}
    for line in lines[1:end]:
        if line.strip():
            key, _, value = line.partition(":")
            labels[key.strip()] = value.strip()
    body = "\n".join(lines[end + 1:]).strip()
    return labels, body


def load_document(path: Path) -> Document:
    labels, body = parse_front_matter(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_LABELS if not labels.get(k)]
    if missing:
        raise ValueError(f"{path.name}: missing labels {missing}")
    if not body:
        raise ValueError(f"{path.name}: document body is empty")
    return Document(source=path.name, text=body, metadata=labels)


def load_documents(docs_dir: Path) -> list[Document]:
    paths = sorted(docs_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no .md documents found in {docs_dir}")
    return [load_document(p) for p in paths]
