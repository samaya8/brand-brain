# Brand Brain

Project II of my 23-day AI Engineer sprint: a **RAG system** that writes on-brand marketing
copy from a company's own documents and shows which documents it used.

> The brand in `data/docs/`, **Dune Brew** (a Dubai specialty coffee company), is
> **fictional**. All products, prices, campaigns and results are invented for this project.

## At a glance

- **Finds the right facts:** the correct document came first for 14 of 15 test questions.
- **Shows its sources:** every piece of copy lists the documents it used.
- **Doesn't guess:** if the documents don't cover a request, it says what is missing.
- **Checks the answer:** copy with an invented `AED` price or an unknown source is rejected.
- **Easy to use:** a web page, an API and command-line scripts, covered by 99 tests.

To try it, see [Run it](#12-run-it-windows-powershell-inside-brand-brain).

## Status

| Day | Task | Status |
|-----|------|--------|
| 7 | Store documents in a vector database | ✅ Done |
| 8 | Build the RAG pipeline (search → prompt → generate, with sources) | ✅ Done |
| 9 | Measure retrieval: 15 test questions, hit rate, two chunk sizes, label filter | ✅ Done |
| 10 | FastAPI + Streamlit page, finish Project II | ✅ Done |
| 11 | Tool-calling agent written by hand (uses Projects I and II) | ⏳ Next |

---

## 1. The problem Brand Brain solves

A marketing team has brand rules, product facts and past campaign results spread over many
documents. An LLM on its own knows none of this, so it invents prices, uses the wrong tone
and can't say where a fact came from.

Brand Brain fixes that with **Retrieval-Augmented Generation (RAG)**:

1. **Retrieve:** find the few passages from the company's documents that matter for a request.
2. **Augment:** put those passages into the LLM prompt.
3. **Generate:** the LLM writes copy based on them and lists the documents it used.

```
Brand docs ─► Chunks + embeddings ─► Qdrant ─► Search ─► LLM ─► Copy with sources
└─────────────── Day 7 ───────────────┘   └────────── Day 8 ──────────┘
```

Day 7 builds the **memory and search** half. Day 8 adds the **writing** half: the prompt, the LLM
and the list of sources.

## 2. Day 7 task (from the sprint plan)

**Store documents in a vector database**

1. Run Qdrant in Docker (or use Chroma)
2. Write or collect about 20 short docs: brand voice guide, product FAQs, old campaign briefs
3. Split the docs into chunks and turn them into embeddings
4. Save each chunk with labels: channel, product, date
5. Write a script that searches by meaning

**Done when:** a search returns the 5 best chunks with scores. ✅

---

## 3. Key concepts

### Document ingestion
Reading files from disk and pulling out their text plus information about them. Each document
here is a Markdown file that starts with a **front matter** block holding its labels:

```markdown
---
title: FAQ - Desert Cold Brew
doc_type: product_faq
channel: website
product: desert-cold-brew
date: 2025-03-01
---
# FAQ: Desert Cold Brew
What is Desert Cold Brew? ...
```

### Chunking
Splitting long text into smaller pieces called **chunks**. One vector for a whole document blurs
many topics together. One vector per focused chunk gives sharper search results, and later
only the relevant chunks go into the LLM prompt.

- **Chunk size** is the maximum length of a piece. Here it's 500 characters.
- **Overlap** is how much each piece repeats from the end of the previous one. Here it's 100
  characters. A sentence cut at a boundary then still appears whole in one of the two chunks.

A real example from this data: the sentence *"drink within 5 days after opening"* sits at the
edge of chunk 1 of the cold brew FAQ. It's whole in chunk 1, and its end repeats at the
start of chunk 2.

### Embeddings
An **embedding model** turns text into a list of numbers called a **vector**. Texts with similar
meaning get vectors that point in similar directions, even with no shared words.

- This project uses **384 numbers per text**, so the vectors have **384 dimensions**.
- **Cosine similarity** measures how close two vectors point. Closer to 1 means more similar.
- Questions and documents **must use the same model**, or their vectors live in different spaces
  and can't be compared. BGE models also expect a short instruction in front of questions, so
  the code uses `passage_embed` for documents and `query_embed` for questions.

### Vector database (Qdrant)
A database built to find the stored vectors closest to a question vector, fast.

| Qdrant term | Meaning here |
|---|---|
| **Collection** | A named group of points with one vector size: `brand_docs` (384, cosine) |
| **Point** | One stored record, one per chunk, with a fixed ID |
| **Vector** | The chunk's 384 numbers |
| **Payload** | JSON stored next to the vector: chunk text + labels |

### Why metadata (labels) matters
- `source` lets answers **list which docs they used** (Day 8).
- `channel`, `product` and `date` let Day 9 **filter** searches (for example, only Instagram docs).
- `chunk_index` / `chunk_count` show where a chunk sits inside its document.

---

## 4. Day 7: what was built, step by step

### Step 1: Qdrant in Docker
`docker-compose.yml` runs `qdrant/qdrant:v1.20.2`. The tag is pinned to match `qdrant-client` 1.20.

- Port **6333** serves the REST API and the web dashboard. Port **6334** serves gRPC.
- Data lives in a **named Docker volume** (`qdrant_storage`), not in a project folder. That
  keeps it safe from OneDrive syncing, which can corrupt database files, and it survives
  removing the container.

**Why Qdrant over Chroma:** it's the plan's first choice, the project flow names it, and later
projects run it inside docker-compose next to other services.

### Step 2: 20 brand documents (`data/docs/`)

| Type | Count | Examples |
|---|---|---|
| `brand_voice` | 5 | core voice, Instagram, email, TikTok, words to use/avoid |
| `product_faq` | 8 | Desert Cold Brew, Saffron Latte, Date Espresso, Brew Kit, delivery, sustainability, allergens, subscriptions |
| `campaign_brief` | 7 | Ramadan 2025, summer cold brew, Saffron Latte launch, gifting, DSF, B2B LinkedIn, back to school |

Channels used: `all`, `instagram`, `tiktok`, `email`, `website`, `linkedin`.

### Step 3: Chunks and embeddings
- `brand_brain/chunking.py` uses a sliding window of 500 characters with 100 characters of
  overlap. It never cuts a word in half and always moves forward.
- `brand_brain/embeddings.py` runs **`BAAI/bge-small-en-v1.5`** through **FastEmbed**. It runs
  locally (ONNX, no PyTorch), so it's free and needs no API key. The model (~70 MB) downloads
  once to `~/.cache/fastembed`.
- The document **title is added to the text that gets embedded**, but not to the stored text. A
  chunk from the middle of a document then still "knows" which product or campaign it's about.

### Step 4: Store each chunk with labels
`brand_brain/store.py` creates the collection and **upserts** one point per chunk:

```python
models.PointStruct(
    id=point_id(c.source, c.chunk_index),   # uuid5 of "file#chunk": same chunk -> same ID
    vector=v,                               # 384 floats
    payload={"text": ..., "source": ..., "chunk_index": ..., "chunk_count": ...,
             "title": ..., "doc_type": ..., "channel": ..., "product": ..., "date": ...},
)
```

The IDs are **deterministic** (same file and chunk number give the same ID), so running ingest
again replaces points instead of duplicating them.

### Step 5: Search by meaning
`search.py` embeds the question with `query_embed`. It then asks Qdrant for the closest
vectors and prints rank, score, labels, source and a text preview.

---

## 5. Day 7 results (real runs)

| Item | Value |
|------|-------|
| Documents | 20 |
| Chunks = stored points | 41 |
| Embedding model | `BAAI/bge-small-en-v1.5` (FastEmbed) |
| Vector size / distance | 384 / cosine |
| Vector database | Qdrant 1.20.2 (Docker), collection `brand_docs`, status green |
| Tests on Day 7 | 21 passed |

**Ingest output**
```
Documents loaded : 20
Chunks created   : 41
Vector dimension : 384
Points in Qdrant : 41
OK: every chunk is stored as one point.
```

**Search: "How long can I keep a can of cold brew after I open it?"**
```
#1  score=0.7526  FAQ - Desert Cold Brew                          (chunk 1/2)
#2  score=0.7423  FAQ - Desert Cold Brew                          (chunk 2/2)
#3  score=0.6679  Campaign Brief - Summer Survival Cold Brew 2025
#4  score=0.6670  Campaign Brief - Summer Survival Cold Brew 2025
#5  score=0.6572  FAQ - Delivery and Returns
```

**Meaning, not keywords: "a present for a colleague who wants to make coffee at home"**
```
#1  score=0.6747  Campaign Brief - Brew Kit Gifting Season 2024
#2  score=0.6517  Campaign Brief - Brew Kit Gifting Season 2024
#3  score=0.6417  FAQ - Dune Brew Kit
```
Neither "present" nor "colleague" appears in those docs. The model matched them on meaning
(gift, colleagues).

**An example stored point** (from `inspect_db.py`)
```json
{
  "text": "your account page or by replying to any subscription email. There is no cancellation fee. ...",
  "source": "13_faq_subscriptions.md",
  "chunk_index": 1,
  "chunk_count": 2,
  "title": "FAQ - Coffee Subscriptions",
  "doc_type": "product_faq",
  "channel": "email",
  "product": "all",
  "date": "2025-04-01"
}
```

**Persistence check:** `docker compose down` deleted the container, `docker compose up -d`
started a new one, and the collection still held **41 points**.

## 6. Day 8: the RAG pipeline

**Task:** connect search, prompt and generation, and make each answer list the docs it used.

**Done when:** answers show which docs they came from. ✅

```
request ─► search (top 5 chunks) ─► group into numbered sources ─► prompt ─► Gemini (JSON)
                                                                                 │
        copy + sources used ◄── look up file names ◄── check the answer ◄────────┘
                                                              │ invalid: say why, ask again
                                                              └─► (3 tries at most)
```

### Step 1: Search
`brand_brain/rag.py` reuses the Day 7 `search()` and takes the 5 closest chunks (`TOP_K`).

### Step 2: Build the prompt
`brand_brain/prompt.py` merges chunks from the same file into one **numbered source**, in reading
order, so the LLM cites documents and not fragments. The system instruction tells the model to use
only facts from the sources, follow the voice rules it finds there, and not repeat expired offers.

### Step 3: Generate and check
`brand_brain/llm.py` calls Gemini, the same provider as Project I. The model must return JSON:

```json
{"text": "the copy", "sources_used": [1, 3], "missing_info": ""}
```

The code doesn't trust that reply. An answer is rejected, and the model is told why, if:

| Check | What it prevents |
|---|---|
| It isn't the expected JSON | A crash further on |
| It cites no source | Copy that can't be traced |
| It cites a number that doesn't exist | Invented sources |
| It has an `AED` price that isn't in the prompt | Invented prices |

These checks catch invented prices and sources. They don't prove every other claim is true, so a
person should still read the copy before it's published.

### Design decisions
- **The LLM returns source numbers, not file names.** The code looks the names up in its own data,
  so a file name can't be invented.
- **"Not enough information" is a valid answer.** If the docs don't cover a request, the model
  leaves the copy empty and says what's missing.
- **Two kinds of retry.** The Gemini SDK retries timeouts, rate limits and server errors with
  growing waits. The project's own loop retries only invalid answers.
- **No framework.** Each step is a plain function, so it can be tested and explained on its own.

### Results (live runs)
Four requests with the real embedding model, Qdrant 1.20.2 (20 docs, 41 points) and
`gemini-3.8-flash`:

| Request | Result | Docs used |
|---|---|---|
| Instagram caption for the Saffron Latte | Copy written | Instagram voice rules, Saffron Latte launch brief |
| Website description of Desert Cold Brew with its price | Copy written, with the correct AED 14 and AED 150 | Words to use/avoid, Desert Cold Brew FAQ, summer brief |
| TikTok caption for "our Ramadan offer" | No copy: that offer has ended | none |
| Instagram caption for a Matcha Latte with its price | No copy: the product isn't in the docs | none |

**Output of the first request**
```
That golden hour feeling.
Our Saffron Latte is brewed with real saffron strands and aromatic cardamom. Tap to order. ✨☕
#DuneBrew #DubaiCoffee #SaffronLatte

Sources used:
  [1] Instagram Voice Rules  (02_voice_instagram.md, score=0.7438)
  [2] Campaign Brief - Saffron Latte Launch 2024  (16_brief_saffron_latte_launch_2024.md, score=0.7133)
```

- Every fact in the two pieces of copy was checked against the source docs. The caption also follows
  the Instagram rules: short hook, product name in line two, approved emojis, required hashtags.
- Gemini took 9 to 12 seconds per answer in the two requests that were timed.
- **Known limit:** the Saffron Latte FAQ, which holds the price, wasn't among the 5 chunks found for
  the first request. Day 9 measures how often search misses a document like this.

Error handling was tested separately with a stand-in for the Gemini API: a 503 error was retried, and
an invented price was rejected and rewritten.

---

## 7. Day 9: measuring the search

**Task:** 15 test questions with the correct doc for each, the hit rate, two chunk sizes and a
label filter.

**Done when:** the README shows the real hit rate before and after each change. ✅

### Method
- **Questions:** `data/eval_questions.json` holds 15 questions about 15 different docs. Each has one
  correct doc and a phrase from it that answers the question. A test checks that the phrase appears
  in no other doc. The questions were written before any search was run and not changed afterwards.
- **Hit rate (hit@k):** the share of questions whose correct doc is among the top k chunks.
- **Chunk sizes:** 500 characters (the baseline) and 250. The overlap stays at 20%.
- **Label filter:** keeps chunks with the chosen label, plus chunks labelled `all`, because general
  rules apply everywhere. Each question is filtered by its product if it names one, else by its
  channel, else by document type.

`evaluate.py` runs all four setups in temporary collections and deletes them afterwards.

### Results (real run)

| Setup | Chunks | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|
| **Baseline:** 500 characters, no filter | 41 | 14/15 (93%) | 14/15 (93%) | 15/15 (100%) |
| 500 characters + label filter | 41 | 14/15 (93%) | 14/15 (93%) | 15/15 (100%) |
| 250 characters, no filter | 80 | 14/15 (93%) | 14/15 (93%) | 15/15 (100%) |
| 250 characters + label filter | 80 | 14/15 (93%) | 14/15 (93%) | 15/15 (100%) |

**Neither change improved the hit rate.** The baseline already puts the correct doc first for 14 of
the 15 questions, so there was almost nothing left to gain.

- **The one weak question** is "What price should I put in an Instagram caption for the Saffron
  Latte?". The FAQ with the price ranks 4th with 500 characters and 5th with 250, behind two
  campaign briefs and the Instagram rules.
- **The filter does work:** with 500 characters it changed the top 5 for 9 of the 15 questions and
  removed 19 of 75 chunks. It doesn't help the weak question, because the chunks ranked above the FAQ
  are labelled `saffron-latte` or `all` too.
- **The choice of label matters:** in a separate check, filtering that question by
  `doc_type=product_faq` moved the FAQ to 1st place. This isn't counted in the table, because the
  label was picked after seeing the result.

### Decision
Keep **500 characters**. It has the same hit rate as 250 with half the chunks to store, and it ranks
the weak question one place higher. The filter stays optional in `search.py`, and `generate.py`
doesn't use it.

### Limits
- 15 questions over 20 short docs is a small, fairly easy test. One question is worth 7 points, so it
  can't separate setups that are close.
- Hit rate checks that the correct **doc** was found, not that the exact passage was.

---

## 8. Day 10: the API and the web page

**Task:** put the pipeline behind a FastAPI service and add a small Streamlit page.

**Done when:** the page works. ✅

```
Browser ─► app.py (Streamlit, port 8501) ─► api.py (FastAPI, port 8001) ─► rag.generate()
                                                                            Qdrant + Gemini
```

### The API (`api.py`)

| Endpoint | What it does |
|---|---|
| `POST /generate` | Takes `{"request": "...", "top_k": 5}`. Returns the copy, the docs it used and the docs it searched |
| `GET /` | Opens the interactive docs (`/docs`) |
| `GET /health` | Returns `ok` and the number of stored chunks, or 503 if the index isn't ready |

Failures become clear errors: **422** for a bad request, **502** if Gemini fails, and **503** if Qdrant,
the index or the API key is missing.

### The page (`app.py`)
One text box and one button. It shows the copy with a copy button and a table of the docs used. If the
docs don't cover the request, it says what is missing and lists the docs it searched.

### Design decisions
- **The page only talks to the API.** All the logic stays in one place, so another client can use it too.
- **The embedding model loads once,** when the API starts, not on every request.
- **Only this computer can open them.** There is no login, so both listen on `127.0.0.1`. Add
  authentication before putting this online.
- **Port 8001,** because Project I's API uses 8000 and Day 11 needs both.

### Results (live, in a real browser with real Gemini)

| Test | What the page showed |
|---|---|
| Email about the Dune Brew Kit as a gift, with its price | The email with the correct AED 299, and 3 docs used |
| TikTok caption for a Matcha Latte | "The brand docs don't have enough information", and why |
| Any request while the API is off | "Can't reach the API", with the command to start it |

- The email took about 30 seconds, nearly all of it waiting for Gemini.
- **Known limit:** the facts in the email were right, but it missed two of the brand's email rules. It had
  no subject line and didn't open with the customer's first name. The code checks prices and sources,
  not style, so a person should still read the copy.

---

## 9. Tests (`python -m pytest -v`, 99 tests)

`tests/test_api_and_page.py` has 20 fast tests for Day 10. They need no Docker and no API key:
- the API returns the copy and the docs it used, and rejects bad requests before the pipeline runs
- each kind of failure becomes a clear error with the right status code
- the page shows the copy, what is missing, or the error, and never sends an empty request

`tests/test_evaluation.py` has 38 fast tests for Day 9. They need no Docker and no API key:
- there are 15 different questions, and only the correct doc holds each answer
- each question's filter keeps the correct doc and at least one other
- the rank and the hit rate are calculated correctly
- the label filter also accepts docs labelled `all`

`tests/test_rag.py` has 19 fast tests for Day 8. They need no Docker and no API key:
- chunks from one file become one source, in reading order
- each kind of bad answer is rejected, and the retry tells the model why
- it stops after 3 invalid answers
- the answer lists only the docs it used
- missing information, an empty request and an empty database are handled clearly
- a missing API key gives a clear error, and the key never appears when settings are printed

`tests/test_loader_and_chunking.py` has 11 fast tests that need no Docker:
- front matter parsing, and rejection of a bad file
- all 20 docs load with every required label
- chunks stay within the size limit, never split words, overlap each other and cover the whole text
- bad chunk settings are rejected
- every chunk inherits its document's labels

`tests/test_vector_store.py` has 11 integration tests against real Qdrant and the real model:
- They use a separate collection, `brand_docs_test`, which is deleted afterwards.
- Every vector has 384 dimensions, for both documents and questions.
- Stored point count equals chunk count.
- A stored point has its vector and correct labels.
- Re-running ingest doesn't create duplicates.
- Search returns 5 results sorted by score.
- Five questions must each return the correct document first.
- The label filter removes chunks from other channels.

The integration tests are skipped automatically if Qdrant isn't running.

---

## 10. Project layout

```
brand-brain/
├── brand_brain/
│   ├── config.py       settings read from .env (no hardcoded secrets)
│   ├── loader.py       read Markdown docs + front-matter labels, validate them
│   ├── chunking.py     overlapping chunks that keep their document's labels
│   ├── embeddings.py   FastEmbed wrapper: passage vs query embeddings
│   ├── store.py        Qdrant: create collection, upsert, count, search
│   ├── pipeline.py     ingest() and search(), used by the scripts and tests
│   ├── prompt.py       chunks -> numbered sources -> LLM prompt
│   ├── llm.py          Gemini call, answer checks and retries
│   ├── rag.py          generate(): search -> prompt -> copy with sources
│   └── evaluation.py   test questions, rank of the correct doc, hit rate
├── data/docs/          the 20 brand documents
├── data/eval_questions.json   15 test questions with the correct doc
├── tests/              unit + integration tests
├── ingest.py           load -> chunk -> embed -> store
├── search.py           semantic search, top-k chunks with scores, optional label filter
├── generate.py         write copy and list the docs it used
├── evaluate.py         hit rate for two chunk sizes, with and without the filter
├── api.py              FastAPI service: /generate and /health
├── app.py              Streamlit page, talks only to the API
├── .streamlit/         page settings (only this computer can open it)
├── inspect_db.py       show collection config and stored points
├── docker-compose.yml  Qdrant with a persistent named volume
├── requirements.txt    pinned dependencies
├── .env.example        configuration template (copy to .env)
└── pytest.ini
```

How the files connect: `app.py` calls `api.py` over HTTP. `api.py` and `generate.py` call `rag.py`,
which uses `pipeline.search` → `prompt` → `llm`. `ingest.py` and `search.py` call `pipeline.py`.
`pipeline.py` uses `loader` → `chunking` → `embeddings` → `store`, and every module reads its
settings from `config.py`.

## 11. Configuration and security

All settings come from `.env`. Ingest, search and evaluation need **no API key**. Only
writing copy (`generate.py` and the API) needs one.

| Variable | Default | Meaning |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant address |
| `QDRANT_COLLECTION` | `brand_docs` | Collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Characters shared between neighbouring chunks |
| `TOP_K` | `5` | Chunks retrieved for each request |
| `GEMINI_API_KEY` | none | Gemini key, needed to write copy |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Model that writes the copy |
| `API_URL` | `http://127.0.0.1:8001` | Where the page finds the API |

`.env`, `.venv/` and caches are listed in `.gitignore` and never committed.

## 12. Run it (Windows PowerShell, inside `brand-brain`)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env               # then add your GEMINI_API_KEY

docker compose up -d                       # start Qdrant on http://localhost:6333
python ingest.py                           # 20 docs -> 41 points
python search.py "Is the saffron in the latte real?"
python search.py "ramadan campaign ideas" --top-k 3
python search.py "how long should a caption be?" --channel instagram   # also --product, --doc-type
python inspect_db.py --limit 2             # see stored vectors + labels
python -m pytest -v                        # 99 tests

# Day 8: see the prompt first (no key needed), then write the copy
python generate.py "Write an Instagram caption for the Saffron Latte in our brand voice" --show-prompt
python generate.py "Write an Instagram caption for the Saffron Latte in our brand voice"
python generate.py "Write an Instagram caption for our new Matcha Latte with its price"   # not in the docs

# Day 9: hit rate for two chunk sizes, with and without the label filter (no key needed)
python evaluate.py

# Day 10: the API and the page, each in its own terminal
uvicorn api:app --port 8001                # API, with interactive docs at http://127.0.0.1:8001/docs
streamlit run app.py                       # page at http://127.0.0.1:8501
```

- **Dashboard:** browse the collection and points at <http://localhost:6333/dashboard>.
- **Stop:** `docker compose down` keeps the data. `docker compose down -v` deletes it.

## 13. Tech stack

Python 3.12 · Qdrant 1.20.2 (Docker) · qdrant-client 1.20.0 · FastEmbed 0.9.1
(`BAAI/bge-small-en-v1.5`) · Gemini (google-genai 3.12.0) · FastAPI · Streamlit · Pydantic ·
python-dotenv · pytest
