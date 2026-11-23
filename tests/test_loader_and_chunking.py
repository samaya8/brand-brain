"""Fast tests: no Docker, no model download."""
import pytest

from brand_brain.chunking import chunk_documents, chunk_text
from brand_brain.config import Settings
from brand_brain.loader import REQUIRED_LABELS, load_documents, parse_front_matter


def test_parse_front_matter_splits_labels_and_body():
    labels, body = parse_front_matter("---\ntitle: X\nchannel: email\n---\n# X\nHello")
    assert labels == {"title": "X", "channel": "email"}
    assert body == "# X\nHello"


def test_missing_front_matter_is_rejected():
    with pytest.raises(ValueError):
        parse_front_matter("no front matter here")


def test_all_20_docs_load_with_every_label():
    docs = load_documents(Settings().docs_dir)
    assert len(docs) == 20
    for d in docs:
        assert all(d.metadata.get(k) for k in REQUIRED_LABELS), d.source
        assert "---" not in d.text[:5]          # front matter removed from the body
    assert {d.metadata["doc_type"] for d in docs} == {"brand_voice", "product_faq", "campaign_brief"}


def test_chunks_respect_size_and_never_split_words():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    words = set(text.split())
    for c in chunks:
        assert len(c) <= 200
        assert set(c.split()) <= words            # only whole words


def test_consecutive_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    a, b = chunk_text(text, chunk_size=200, chunk_overlap=50)[:2]
    assert b.split()[0] in a.split()              # chunk 2 begins inside chunk 1


def test_chunks_cover_the_whole_text():
    text = " ".join(f"word{i}" for i in range(400))
    covered = set(w for c in chunk_text(text, 200, 50) for w in c.split())
    assert covered == set(text.split())


def test_short_text_is_one_chunk():
    assert chunk_text("Slow roasted. Fast loved.", 500, 100) == ["Slow roasted. Fast loved."]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_chunk_settings_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size, overlap)


def test_chunks_inherit_document_labels():
    docs = load_documents(Settings().docs_dir)
    for c in chunk_documents(docs, 500, 100):
        parent = next(d for d in docs if d.source == c.source)
        assert c.metadata == parent.metadata
        assert 0 <= c.chunk_index < c.chunk_count
