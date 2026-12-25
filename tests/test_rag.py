"""Day 8 tests: no Docker, no model download, no API key. Search and Gemini are replaced by fakes."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from brand_brain import rag
from brand_brain.config import Settings
from brand_brain.llm import MAX_ATTEMPTS, InvalidAnswer, make_client, parse_draft
from brand_brain.prompt import build_prompt, group_sources


def hit(source, index, score, text):
    return SimpleNamespace(score=score, payload={
        "source": source, "chunk_index": index, "chunk_count": 2, "text": text,
        "title": f"Title of {source}", "channel": "instagram", "product": "saffron-latte",
        "doc_type": "product_faq", "date": "2025-03-01"})


HITS = [
    hit("07_faq.md", 1, 0.81, "Price: AED 24 at all kiosks."),
    hit("02_voice.md", 0, 0.78, "Keep captions under 60 words."),
    hit("07_faq.md", 0, 0.70, "Made with real saffron."),
]


class FakeGemini:
    """Returns the given replies in order and records the prompts it received."""

    def __init__(self, *replies):
        self.replies, self.prompts, self.models = list(replies), [], self

    def generate_content(self, *, model, contents, config):
        self.prompts.append(contents)
        return SimpleNamespace(text=self.replies.pop(0))


def reply(text="Golden hour, in a cup. AED 24.", sources=(1, 2), missing=""):
    return json.dumps({"text": text, "sources_used": list(sources), "missing_info": missing})


@pytest.fixture
def fake_search(monkeypatch):
    calls = []

    def search(settings, query, top_k, embedder=None):
        calls.append((query, top_k))
        return HITS

    monkeypatch.setattr(rag, "search", search)
    return calls


# --- prompt ---

def test_chunks_of_one_file_become_one_source_in_reading_order():
    docs = group_sources(HITS)
    assert [(d.number, d.source) for d in docs] == [(1, "07_faq.md"), (2, "02_voice.md")]
    assert docs[0].score == 0.81
    assert docs[0].text.index("real saffron") < docs[0].text.index("AED 24")


def test_prompt_contains_numbered_sources_and_the_request():
    prompt = build_prompt("Write a caption", group_sources(HITS))
    assert "[1] Title of 07_faq.md" in prompt
    assert "[2] Title of 02_voice.md" in prompt
    assert prompt.endswith("REQUEST\nWrite a caption")


# --- answer checks ---

@pytest.mark.parametrize("raw,reason", [
    (None, "JSON"),
    ("not json", "JSON"),
    ('{"text": "hi"}', "JSON"),
    (reply(sources=()), "does not cite"),
    (reply(sources=(1, 9)), "do not exist"),
    (reply(text="Only AED 10 today"), "prices"),
    (reply(text="", sources=()), "missing_info"),
])
def test_bad_answers_are_rejected(raw, reason):
    with pytest.raises(InvalidAnswer, match=reason):
        parse_draft(raw, "Price: AED 24", source_count=2)


def test_price_check_ignores_formatting():
    assert parse_draft(reply(text="From aed1,200.00"), "Costs AED 1200", 2).text


# --- full pipeline ---

def test_answer_lists_only_the_docs_it_used(fake_search):
    answer = rag.generate(Settings(), "caption", client=FakeGemini(reply(sources=(2,))))
    assert [s.source for s in answer.sources] == ["02_voice.md"]
    assert [s.source for s in answer.retrieved] == ["07_faq.md", "02_voice.md"]


def test_top_k_is_passed_to_the_search(fake_search):
    settings = replace(Settings(), top_k=4)
    rag.prepare(settings, "a")
    rag.prepare(settings, "b", top_k=8)
    assert fake_search == [("a", 4), ("b", 8)]


def test_invalid_answer_is_retried_with_the_reason(fake_search):
    gemini = FakeGemini(reply(text="Only AED 10"), reply())
    assert rag.generate(Settings(), "caption", client=gemini).text.startswith("Golden hour")
    assert "rejected" not in gemini.prompts[0]
    assert "rejected: mentions AED prices" in gemini.prompts[1]


def test_gives_up_after_max_attempts(fake_search):
    gemini = FakeGemini(*["bad"] * (MAX_ATTEMPTS + 1))
    with pytest.raises(InvalidAnswer):
        rag.generate(Settings(), "caption", client=gemini)
    assert len(gemini.prompts) == MAX_ATTEMPTS


def test_says_what_is_missing_instead_of_inventing(fake_search):
    gemini = FakeGemini(reply(text="", sources=(), missing="No matcha product in the docs."))
    answer = rag.generate(Settings(), "matcha caption", client=gemini)
    assert (answer.text, answer.sources) == ("", [])
    assert "matcha" in answer.missing_info


def test_empty_request_and_empty_database_fail_clearly(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda *a: [])
    with pytest.raises(ValueError):
        rag.prepare(Settings(), "  ")
    with pytest.raises(RuntimeError, match="ingest.py"):
        rag.prepare(Settings(), "caption")


# --- API key ---

@pytest.mark.parametrize("key", ["", "your-key-here"])
def test_missing_api_key_fails_clearly(key):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        make_client(key)


def test_api_key_is_never_printed():
    assert "secret-123" not in repr(replace(Settings(), gemini_api_key="secret-123"))
