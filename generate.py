"""Write on-brand copy from the brand docs and list the docs it used.

Usage:  python generate.py "Write an Instagram caption for the Saffron Latte in our brand voice"
        python generate.py "..." --top-k 8
        python generate.py "..." --show-prompt     (search + prompt only, no API key needed)
"""
import argparse
import sys

from google.genai.errors import APIError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from brand_brain.config import Settings
from brand_brain.llm import InvalidAnswer
from brand_brain.rag import generate, prepare


def run(args) -> None:
    settings = Settings()
    if args.show_prompt:
        print(prepare(settings, args.request, args.top_k)[0])
        return

    answer = generate(settings, args.request, args.top_k)
    if not answer.text:
        print(f"Not enough information in the brand docs: {answer.missing_info}\n\nDocs searched:")
        listed = answer.retrieved
    else:
        print(f"{answer.text}\n\nSources used:")
        listed = answer.sources
    for s in listed:
        print(f"  [{s.number}] {s.title}  ({s.source}, score={s.score:.4f})")


def main() -> None:
    # Windows consoles may not default to UTF-8, and captions can contain emojis.
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Generate on-brand copy with sources")
    parser.add_argument("request")
    parser.add_argument("--top-k", type=int, default=None, help="chunks to retrieve (default: TOP_K)")
    parser.add_argument("--show-prompt", action="store_true", help="print the prompt and stop")
    args = parser.parse_args()
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        run(args)
    except ResponseHandlingException:
        raise SystemExit("ERROR: can't reach Qdrant. Start it with: docker compose up -d")
    except UnexpectedResponse as err:
        hint = " Run `python ingest.py` first." if err.status_code == 404 else ""
        raise SystemExit(f"ERROR: Qdrant returned {err.status_code}.{hint}")
    except APIError as err:
        raise SystemExit(f"ERROR: Gemini returned {err.code}: {err.message}")
    except InvalidAnswer as err:
        raise SystemExit(f"ERROR: Gemini gave no valid answer after several tries: {err}")
    except (RuntimeError, ValueError) as err:
        raise SystemExit(f"ERROR: {err}")


if __name__ == "__main__":
    main()
