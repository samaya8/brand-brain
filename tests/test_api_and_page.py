"""Day 10 tests: no Docker, no model download, no API key. The pipeline and the HTTP call are fakes."""
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai.errors import APIError
from qdrant_client.http.exceptions import ResponseHandlingException
from streamlit.testing.v1 import AppTest

import api
from brand_brain.llm import InvalidAnswer
from brand_brain.prompt import SourceDoc
from brand_brain.rag import Answer

APP = str(Path(api.__file__).with_name("app.py"))
VOICE = SourceDoc(1, "02_voice.md", "Instagram Voice Rules", "instagram", "all", "2025-02-01", 0.74381, "...")
BRIEF = SourceDoc(2, "16_brief.md", "Saffron Latte Launch", "instagram", "saffron-latte", "2024-10-01", 0.7133, "...")
REPLY = {
    "text": "Golden hour, in a cup.", "missing_info": "",
    "sources": [{"number": 1, "title": "Instagram Voice Rules", "file": "02_voice.md", "score": 0.7438}],
    "retrieved": [{"number": 1, "title": "Instagram Voice Rules", "file": "02_voice.md", "score": 0.7438}],
}


# --- API ---

@pytest.fixture
def client():
    api.app.state.embedder = None            # the startup step that loads the real model isn't run
    return TestClient(api.app)


def fake_generate(monkeypatch, result):
    calls = []

    def generate(settings, request, top_k, embedder):
        calls.append((request, top_k))
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(api, "generate", generate)
    return calls


def test_generate_returns_copy_and_the_docs_it_used(client, monkeypatch):
    calls = fake_generate(monkeypatch, Answer("caption", "Golden hour.", "", [VOICE], [VOICE, BRIEF]))
    response = client.post("/generate", json={"request": "caption", "top_k": 3})
    assert response.status_code == 200
    assert response.json()["text"] == "Golden hour."
    assert response.json()["sources"] == [
        {"number": 1, "title": "Instagram Voice Rules", "file": "02_voice.md", "score": 0.7438}]
    assert [d["file"] for d in response.json()["retrieved"]] == ["02_voice.md", "16_brief.md"]
    assert calls == [("caption", 3)]


@pytest.mark.parametrize("body", [{}, {"request": ""}, {"request": "x" * 1001}, {"request": "x", "top_k": 0}])
def test_bad_requests_never_reach_the_pipeline(client, monkeypatch, body):
    calls = fake_generate(monkeypatch, None)
    assert client.post("/generate", json=body).status_code == 422
    assert calls == []


@pytest.mark.parametrize("error,status,message", [
    (ResponseHandlingException(Exception("refused")), 503, "docker compose up"),
    (RuntimeError("GEMINI_API_KEY is not set."), 503, "GEMINI_API_KEY"),
    (APIError(429, {"error": {"message": "quota"}}), 502, "429"),
    (InvalidAnswer("not the expected JSON"), 502, "no valid answer"),
    (ValueError("the request is empty"), 422, "empty"),
])
def test_failures_become_clear_errors(client, monkeypatch, error, status, message):
    fake_generate(monkeypatch, error)
    response = client.post("/generate", json={"request": "caption"})
    assert response.status_code == status
    assert message in response.json()["detail"]


@pytest.mark.parametrize("chunks,status", [(41, 200), (0, 503)])
def test_health_reports_whether_the_index_is_ready(client, monkeypatch, chunks, status):
    monkeypatch.setattr(api, "VectorStore", lambda url, collection: SimpleNamespace(count=lambda: chunks))
    assert client.get("/health").status_code == status


def test_home_opens_the_interactive_docs(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.url.path == "/docs"


# --- page ---

def submit(monkeypatch, text, reply):
    """Open the page, type a request, press the button. `reply` is a response or an error."""
    def post(url, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx, "post", post)
    page = AppTest.from_file(APP, default_timeout=20).run()
    page.text_area[0].input(text)
    page.button[0].click()
    page.run()
    assert not page.exception
    return page


def test_page_shows_the_copy_and_the_docs_used(monkeypatch):
    page = submit(monkeypatch, "caption", httpx.Response(200, json=REPLY))
    assert page.code[0].value == "Golden hour, in a cup."
    assert "02_voice.md" in page.table[0].value.to_string()


def test_page_says_what_is_missing(monkeypatch):
    reply = REPLY | {"text": "", "missing_info": "No matcha product.", "sources": []}
    page = submit(monkeypatch, "matcha", httpx.Response(200, json=reply))
    assert "No matcha product." in page.info[0].value
    assert not page.code


@pytest.mark.parametrize("reply,message", [
    (httpx.ConnectError("refused"), "uvicorn api:app"),
    (httpx.ReadTimeout("slow"), "too long"),
    (httpx.Response(503, json={"detail": "Can't reach Qdrant."}), "Can't reach Qdrant."),
    (httpx.Response(500, text="Internal Server Error"), "500"),
])
def test_page_shows_errors_clearly(monkeypatch, reply, message):
    assert message in submit(monkeypatch, "caption", reply).error[0].value


def test_page_does_not_send_an_empty_request(monkeypatch):
    page = submit(monkeypatch, "   ", AssertionError("the API must not be called"))
    assert "Type a request" in page.warning[0].value
