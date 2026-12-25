"""Measure the search hit rate on 15 test questions: two chunk sizes, with and without a label filter.

Usage:  python evaluate.py

Each chunk size gets its own temporary collection, so the real 'brand_docs' data is untouched.
"""
from dataclasses import replace

from qdrant_client.http.exceptions import ResponseHandlingException

from brand_brain.config import Settings
from brand_brain.embeddings import Embedder
from brand_brain.evaluation import evaluate, hit_rate, load_questions
from brand_brain.pipeline import ingest
from brand_brain.store import VectorStore

CHUNK_SETTINGS = [(500, 100), (250, 50)]     # (size, overlap): the overlap stays at 20%
TOP_KS = (1, 3, 5)


def run() -> None:
    base = Settings()
    questions = load_questions(base.questions_file)
    embedder = Embedder(base.embedding_model, base.model_cache_dir)

    results = {}                              # (chunk size, filter on?) -> rank per question
    for size, overlap in CHUNK_SETTINGS:
        settings = replace(base, collection=f"{base.collection}_eval_{size}",
                           chunk_size=size, chunk_overlap=overlap)
        store = VectorStore(settings.qdrant_url, settings.collection)
        try:
            report = ingest(settings, embedder)
            print(f"chunk size {size}, overlap {overlap}: {report.stored} chunks")
            for use_labels in (False, True):
                results[size, use_labels] = evaluate(store, questions, embedder, use_labels, max(TOP_KS))
        finally:
            store.client.delete_collection(settings.collection)

    print(f"\n{'Setup':<26}" + "".join(f"{f'hit@{k}':>14}" for k in TOP_KS))
    for (size, use_labels), ranks in results.items():
        name = f"{size} chars, {'label filter' if use_labels else 'no filter'}"
        cells = [f"{round(hit_rate(ranks, k) * len(ranks))}/{len(ranks)} ({hit_rate(ranks, k):.0%})" for k in TOP_KS]
        print(f"{name:<26}" + "".join(f"{c:>14}" for c in cells))

    print("\nRank of the correct doc for each question ('-' = not in the top 5)")
    print("".join(f"{f'{size}{'+filter' if f else ''}':>12}" for size, f in results) + "  question")
    for i, q in enumerate(questions):
        print("".join(f"{ranks[i] or '-':>12}" for ranks in results.values()) + f"  {q.question}")


def main() -> None:
    try:
        run()
    except ResponseHandlingException:
        raise SystemExit("ERROR: can't reach Qdrant. Start it with: docker compose up -d")


if __name__ == "__main__":
    main()
