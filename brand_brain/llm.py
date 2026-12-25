"""Call Gemini and accept only answers that pass our own checks."""
import re

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from .prompt import SYSTEM_INSTRUCTION

MAX_ATTEMPTS = 3          # tries to get a valid answer
TIMEOUT_MS = 60_000
PRICE = re.compile(r"AED\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


class Draft(BaseModel):
    """The JSON shape Gemini must return."""
    text: str = Field(description="The finished copy, ready to publish. Empty if the sources are not enough.")
    sources_used: list[int] = Field(description="Numbers of the sources used, e.g. [1, 3].")
    missing_info: str = Field(description="What the sources lack. Empty if the copy was written.")


class InvalidAnswer(Exception):
    """Gemini replied, but the reply broke one of our rules."""


def make_client(api_key: str) -> genai.Client:
    if not api_key or api_key == "your-key-here":
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file (see .env.example).")
    # The SDK retries timeouts, rate limits (429) and server errors (5xx) with backoff.
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=4)))


def _prices(text: str) -> set[float]:
    return {float(p.replace(",", "")) for p in PRICE.findall(text)}


def parse_draft(raw: str | None, prompt: str, source_count: int) -> Draft:
    """Validate the raw reply. `prompt` is what the model saw, so it holds every allowed price."""
    try:
        draft = Draft.model_validate_json(raw or "")
    except ValidationError as err:
        raise InvalidAnswer(f"not the expected JSON ({err.error_count()} problem(s))") from err

    if not draft.text.strip():
        if not draft.missing_info.strip():
            raise InvalidAnswer("text is empty but missing_info does not say why")
        return draft
    if not draft.sources_used:
        raise InvalidAnswer("the copy does not cite any source")
    unknown = sorted(n for n in set(draft.sources_used) if not 1 <= n <= source_count)
    if unknown:
        raise InvalidAnswer(f"cites sources that do not exist: {unknown}")
    invented = sorted(_prices(draft.text) - _prices(prompt))
    if invented:
        raise InvalidAnswer(f"mentions AED prices that are not in the sources: {invented}")
    return draft


def write_copy(client: genai.Client, model: str, prompt: str, source_count: int) -> Draft:
    """Ask Gemini for copy. If an answer is invalid, say why and ask again, up to MAX_ATTEMPTS."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=Draft,
        temperature=0.7,
    )
    contents = prompt
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = client.models.generate_content(model=model, contents=contents, config=config)
        try:
            return parse_draft(response.text, prompt, source_count)
        except InvalidAnswer as err:
            if attempt == MAX_ATTEMPTS:
                raise
            contents = f"{prompt}\n\nYour last answer was rejected: {err}. Fix that and answer again."
    raise AssertionError("unreachable")
