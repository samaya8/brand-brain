"""Small web page for Brand Brain. It only talks to the API, so start api.py first.

Usage:  streamlit run app.py
"""
import httpx
import streamlit as st

from brand_brain.config import Settings

API_URL = Settings().api_url
TIMEOUT_S = 180           # Gemini may be retried several times


def ask_api(request: str) -> tuple[dict | None, str]:
    """Return (answer, error). Exactly one of them is filled."""
    try:
        response = httpx.post(f"{API_URL}/generate", json={"request": request}, timeout=TIMEOUT_S)
    except httpx.TimeoutException:
        return None, "The API took too long to answer. Try again."
    except httpx.TransportError:
        return None, "Can't reach the API. Start it with: uvicorn api:app --port 8001"
    if response.is_success:
        return response.json(), ""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    return None, detail if isinstance(detail, str) else f"The API returned an error ({response.status_code})."


def show_docs(docs: list[dict]) -> None:
    st.table([{"#": d["number"], "Document": d["title"], "File": d["file"], "Score": f"{d['score']:.2f}"}
              for d in docs])


st.set_page_config(page_title="Brand Brain", page_icon="☕")
st.title("Brand Brain")
st.write("Writes marketing copy from the Dune Brew brand docs and shows which docs it used.")

with st.form("copy"):
    request = st.text_area("What should I write?", max_chars=1000,
                           placeholder="Write an Instagram caption for the Saffron Latte in our brand voice")
    submitted = st.form_submit_button("Write copy", type="primary")

if submitted and not request.strip():
    st.warning("Type a request first.")
elif submitted:
    with st.spinner("Searching the docs and writing..."):
        answer, error = ask_api(request)
    if error:
        st.error(error)
    elif answer["text"]:
        st.subheader("Copy")
        st.code(answer["text"], language=None, wrap_lines=True)      # comes with a copy button
        st.subheader("Docs used")
        show_docs(answer["sources"])
        st.caption("Read the copy before publishing. Only prices and sources are checked automatically.")
    else:
        st.info(f"The brand docs don't have enough information. {answer['missing_info']}")
        st.subheader("Docs searched")
        show_docs(answer["retrieved"])
