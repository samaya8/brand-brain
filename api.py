"""FastAPI service: write on-brand copy over HTTP and return the docs it used.

Usage:  uvicorn api:app --port 8001        (try it at http://127.0.0.1:8001/docs)

Port 8001, because Project I (Campaign Segmenter) already uses 8000.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from google.genai.errors import APIError
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from brand_brain.config import Settings
from brand_brain.embeddings import Embedder
from brand_brain.llm import InvalidAnswer
from brand_brain.prompt import SourceDoc
from brand_brain.rag import generate
from brand_brain.store import VectorStore

settings = Settings()

QDRANT_DOWN = "Can't reach Qdrant. Start it with: docker compose up -d"
NO_INDEX = "The search index isn't ready. Run: python ingest.py"


class CopyRequest(BaseModel):
    request: str = Field(min_length=1, max_length=1000, examples=["Write an Instagram caption for the Saffron Latte"])
    top_k: int = Field(default=settings.top_k, ge=1, le=20, description="Chunks to retrieve")


class Source(BaseModel):
    number: int
    title: str
    file: str
    score: float


class CopyResponse(BaseModel):
    text: str = Field(description="The copy. Empty if the docs were not enough.")
    missing_info: str = Field(description="What the docs lack. Empty if copy was written.")
    sources: list[Source] = Field(description="Docs the copy used")
    retrieved: list[Source] = Field(description="Every doc the LLM was shown")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loaded once at startup, so requests don't wait for the embedding model.
    app.state.embedder = Embedder(settings.embedding_model, settings.model_cache_dir)
    yield


app = FastAPI(title="Brand Brain", description="On-brand copy with its sources", lifespan=lifespan)


def _sources(docs: list[SourceDoc]) -> list[Source]:
    return [Source(number=d.number, title=d.title, file=d.source, score=round(d.score, 4)) for d in docs]


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """Opening the API's address in a browser shows the interactive docs, not a 404."""
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    """Is Qdrant reachable and does the index hold chunks?"""
    try:
        chunks = VectorStore(settings.qdrant_url, settings.collection).count()
    except ResponseHandlingException:
        raise HTTPException(503, QDRANT_DOWN)
    except UnexpectedResponse:
        raise HTTPException(503, NO_INDEX)
    if chunks == 0:
        raise HTTPException(503, NO_INDEX)
    return {"status": "ok", "chunks": chunks}


@app.post("/generate")
def write(body: CopyRequest) -> CopyResponse:
    """Search the brand docs, write the copy and list the docs it used."""
    try:
        answer = generate(settings, body.request, body.top_k, app.state.embedder)
    except ResponseHandlingException:
        raise HTTPException(503, QDRANT_DOWN)
    except UnexpectedResponse:
        raise HTTPException(503, NO_INDEX)
    except APIError as err:
        raise HTTPException(502, f"Gemini returned an error ({err.code}). Try again in a minute.")
    except InvalidAnswer as err:
        raise HTTPException(502, f"Gemini gave no valid answer after several tries: {err}")
    except ValueError as err:                    # empty request
        raise HTTPException(422, str(err))
    except RuntimeError as err:                  # no API key, or an empty index
        raise HTTPException(503, str(err))
    return CopyResponse(text=answer.text, missing_info=answer.missing_info,
                        sources=_sources(answer.sources), retrieved=_sources(answer.retrieved))
