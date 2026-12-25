"""Search the brand docs by meaning and print the best chunks with their scores.

Usage:  python search.py "how long does cold brew last after opening?"
        python search.py "ramadan campaign ideas" --top-k 3
        python search.py "how long should a caption be?" --channel instagram
"""
import argparse
import textwrap

from brand_brain.config import Settings
from brand_brain.pipeline import search


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over Brand Brain docs")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    # Label filters. Docs labelled "all" are always kept.
    parser.add_argument("--channel", help="e.g. instagram, tiktok, email, website, linkedin")
    parser.add_argument("--product", help="e.g. saffron-latte, desert-cold-brew")
    parser.add_argument("--doc-type", help="brand_voice, product_faq or campaign_brief")
    args = parser.parse_args()
    labels = {k: v for k in ("channel", "product", "doc_type") if (v := getattr(args, k))}

    hits = search(Settings(), args.query, args.top_k, labels=labels)
    print(f'Query: "{args.query}"  ->  top {len(hits)} chunks\n')
    for rank, hit in enumerate(hits, start=1):
        p = hit.payload
        print(f"#{rank}  score={hit.score:.4f}  {p['title']}")
        print(f"    labels: channel={p['channel']}  product={p['product']}  "
              f"date={p['date']}  type={p['doc_type']}")
        print(f"    source: {p['source']}  (chunk {p['chunk_index'] + 1}/{p['chunk_count']})")
        print(textwrap.indent(textwrap.fill(p["text"][:300] + ("..." if len(p["text"]) > 300 else ""), 88), "    > "))
        print()


if __name__ == "__main__":
    main()
