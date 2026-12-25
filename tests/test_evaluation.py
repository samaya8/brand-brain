"""Day 9 tests: no Docker, no model download. They check the questions and the scoring."""
from types import SimpleNamespace

import pytest

from brand_brain.config import Settings
from brand_brain.evaluation import evaluate, find_rank, hit_rate, load_questions
from brand_brain.loader import load_documents
from brand_brain.store import label_filter

QUESTIONS = load_questions(Settings().questions_file)
DOCS = load_documents(Settings().docs_dir)


def hits(*sources):
    return [SimpleNamespace(payload={"source": s}) for s in sources]


# --- the test questions ---

def test_there_are_15_different_questions():
    assert len({q.question for q in QUESTIONS}) == len(QUESTIONS) == 15


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q.source)
def test_only_the_correct_doc_holds_the_answer(q):
    assert [d.source for d in DOCS if q.evidence in " ".join(d.text.split())] == [q.source]


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q.source)
def test_the_filter_keeps_the_correct_doc_and_others_too(q):
    kept = [d.source for d in DOCS if all(d.metadata[k] in (v, "all") for k, v in q.labels.items())]
    assert q.source in kept
    assert len(kept) > 1                      # a filter that leaves one doc would give the answer away


# --- scoring ---

def test_rank_is_the_first_chunk_of_the_correct_doc():
    assert find_rank(hits("a.md", "b.md", "b.md"), "b.md") == 2
    assert find_rank(hits("a.md"), "b.md") is None


def test_hit_rate_counts_correct_docs_within_top_k():
    ranks = [1, 3, None, 5]
    assert [hit_rate(ranks, k) for k in (1, 3, 5)] == [0.25, 0.5, 0.75]


def test_hit_rate_needs_questions():
    with pytest.raises(ValueError):
        hit_rate([], 5)


def test_evaluate_uses_the_labels_only_when_asked():
    seen = []

    def search(vector, top_k, labels):
        seen.append(labels)
        return hits(QUESTIONS[0].source)

    store = SimpleNamespace(search=search)
    embedder = SimpleNamespace(embed_query=lambda text: [0.0])
    assert evaluate(store, QUESTIONS[:1], embedder, use_labels=False) == [1]
    assert evaluate(store, QUESTIONS[:1], embedder, use_labels=True) == [1]
    assert seen == [None, QUESTIONS[0].labels]


# --- label filter ---

def test_label_filter_also_accepts_docs_for_all():
    [condition] = label_filter({"channel": "instagram"}).must
    assert condition.key == "channel"
    assert condition.match.any == ["instagram", "all"]


@pytest.mark.parametrize("labels", [None, {}])
def test_no_labels_means_no_filter(labels):
    assert label_filter(labels) is None
