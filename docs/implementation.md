# Movie Buddy — Implementation Plan

This implementation plan translates [problemStatement.md](file:///c:/Users/danu1/Desktop/My%20projects/Movie%20recommender/docs/problemStatement.md) and [architecture.md](file:///c:/Users/danu1/Desktop/My%20projects/Movie%20recommender/docs/architecture.md) into **10 sequential phases (Phases 0–9)**. Every phase uses **free models, free tools, and free-tier hosting limits** only.

---

## Global Free-Tier & Technical Constraints
- **Runtime:** Python 3.11
- **Embeddings:** `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX, MIT license) — **no PyTorch**, **no `sentence-transformers`**
- **Vector Store:** `chromadb` (local and persistent)
- **LLM:** Groq free tier (API key in `.env`, never committed; keep prompts compact to stay within free-tier RPM/TPM limits)
- **Hosting:** Render free web service (**512 MB RAM** cap, `< 5s` warm latency target)
- **Exclusions:** No web scraping, no external APIs/data sources, no user accounts/logins/watch history, no paid tools

---

## Phase 0: Setup

- **Goal:** Establish a reproducible Python 3.11 project skeleton, free-only dependency list, and secure `.env` configuration.
- **Tasks:**
  1. Initialize the project directory structure (`src/`, `tests/`, `chroma_db/`, `data/`, `docs/`).
  2. Create a Python 3.11 virtual environment and `requirements.txt` pinned to lightweight, free packages (`openpyxl`, `pandas`, `fastembed`, `chromadb`, `groq`, `python-dotenv`, web framework such as `fastapi` + `uvicorn` or `streamlit`/`gradio` compatible with 512 MB RAM).
  3. Create `.env.example` (with `GROQ_API_KEY=`) and `.gitignore` (excluding `.env`, `.venv/`, `chroma_db/` if rebuilt or tracked per deploy strategy, `__pycache__/`).
  4. Create local `.env` with a valid Groq free-tier API key and verify `fastembed` + `chromadb` + `groq` imports work without PyTorch.
- **Exit Criteria:**
  - `python --version` reports `3.11.x`.
  - All dependencies install cleanly with zero PyTorch / `sentence-transformers` packages.
  - `.env` is ignored by Git and `GROQ_API_KEY` loads via `python-dotenv`.

---

## Phase 1: Load and Clean the Data

- **Goal:** Load `data/movie_buddy_starter_3000.xlsx` (`Titles` and `Where to watch`), normalize fields, and join Indian streaming availability per `title_id`.
- **Tasks:**
  1. Read `Titles` (3,000 rows, 39 columns) and `Where to watch` (8,886 rows, 7 columns) using `openpyxl` / `pandas`.
  2. Clean `Titles`:
     - Replace empty `certification_in` values with `"Unknown"` (never treat empty as safe or unsafe).
     - Cast `release_year`, `runtime_min`, `seasons`, `episodes`, `binge_hours`, `rating`, `vote_count`, `popularity` to clean numeric types (handling nulls for movies vs. series).
     - Normalize boolean flags (`free_to_watch`, `has_plot`).
  3. Clean `Where to watch`:
     - Filter/verify `region == "IN"`.
     - Standardize platform names using **`platform_group`** (e.g., `Netflix`, `Amazon Prime Video`, `JioHotstar`, `Prime Video add on`).
     - Retain `access_type` (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`) and `as_of`.
  4. Join `Where to watch` onto `Titles` by `title_id` so each title carries its structured list of Indian watch options and `as_of` dates.
- **Exit Criteria:**
  - Exactly 3,000 cleaned title records are produced with 0 duplicate `title_id`s.
  - Every empty `certification_in` is `"Unknown"`.
  - Every title with entries in `Where to watch` has linked `platform_group`, `access_type`, and `as_of` values.

---

## Phase 2: Chunking

- **Goal:** Prepare one self-contained, embedding-ready document and structured metadata payload per `title_id` using the **1 Entity = 1 Chunk (Enriched `search_text` + Metadata)** strategy.
- **Tasks:**
  1. Use **1 chunk per `title_id`** (3,000 chunks total; no fixed-size or sliding-window splitting, since `search_text` is 10–184 words and fits well inside `BAAI/bge-small-en-v1.5`'s 512-token limit).
  2. Enrich `search_text` by appending non-empty vibe and credit fields (`Mood`, `Themes`, `Intensity`, `Watch with`, `Director/Creator`, `Cast`) so natural-language vibe queries match semantically without diluting plot context.
  3. Handle edge cases where `has_plot` is `FALSE` (`0`) by ensuring title, year, language, genres, keywords, and `mood`/`themes` are still present in the document text.
  4. Construct flat, ChromaDB-compatible metadata dictionaries (strictly `str`, `int`, `float`, `bool` — no `None` or nested objects) per `title_id` covering all filterable and display fields: `title_id`, `type`, `title`, `original_title`, `language`, `industry`, `release_year`, `era`, `runtime_min`, `length_bucket`, `seasons`, `episodes`, `binge_hours`, `certification_in` (`Unknown` preserved), `intensity`, `watch_with`, `content_notes`, `free_to_watch`, `platform_groups`, `access_types`, `rating`, `vote_count`, `popularity`, `hook`, `overview`, `tmdb_url`, `poster_url`, `watch_page_url`, `imdb_url`, `data_as_of`, and `watch_options_json`.
  5. Save all 3,000 chunks to `data/processed/chunks.jsonl`.
- **Exit Criteria:**
  - `data/processed/chunks.jsonl` contains 3,000 chunks with unique `id == title_id` and non-empty enriched document text (< 350 words each).
  - All metadata values conform strictly to ChromaDB scalar types (`str`, `int`, `float`, `bool`).

---

## Phase 3: Embeddings and Vector Database

- **Goal:** Generate ONNX embeddings offline using **FastEmbed (`BAAI/bge-small-en-v1.5`)** and persist the collection in local **ChromaDB** at `data/chroma/`.
- **Tasks:**
  1. Initialize `fastembed.TextEmbedding(model_name="BAAI/bge-small-en-v1.5")` (384-dim, ONNX CPU, MIT license, zero PyTorch).
  2. Batch-embed all 3,000 enriched chunk documents from `data/processed/chunks.jsonl` offline in memory-safe batches (e.g., batch size 100).
  3. Create/reset a persistent ChromaDB `PersistentClient(path="data/chroma")` with collection `movie_buddy_titles` using cosine similarity (`hnsw:space = cosine`) and upsert IDs, embeddings, documents, and metadata.
  4. Write a verification check that reloads `data/chroma/` from disk, confirms `collection.count() == 3000`, and tests a sample semantic + metadata query (e.g., family thriller).
- **Exit Criteria:**
  - Local `data/chroma/` directory contains the persisted ChromaDB collection with `3,000` vectors.
  - Reloading from disk and running a sample query returns relevant titles with full metadata and `watch_options_json` without re-embedding the dataset.

---

## Phase 4: Retrieval

- **Goal:** Implement rule-based (no-LLM) natural-language filter + vibe retrieval on `data/chroma/`, `"more like <title>"` similarity search, and zero-match filter relaxation.
- **Tasks:**
  1. Build a rule-based query parser (`src/retrieve.py`) using regex/keywords to extract structured filters: `type` (`Movie`/`Series`), `language` (`$in` for OR like *"Kannada or Hindi"*), `industry`, `era`/`release_year`, length (`runtime_min <= N` with `> 0` to skip `-1.0` nulls, `seasons`), `free_to_watch`, `certification_in`, `intensity`, `platform_group` (with aliases like *"Hotstar"* → `JioHotstar`, *"Prime"* → `Amazon Prime Video`), `watch_with`, and `content_notes` exclusions.
  2. Combine ChromaDB scalar `where` filtering with FastEmbed (`BAAI/bge-small-en-v1.5`) cosine similarity (`n_results=25`), then apply Python post-filters for multi-value fields (`platform_groups`, `watch_with`, `content_notes`) and return the top 5 distinct titles with similarity scores.
  3. Implement `"more like <title>"` detection: look up the seed title in ChromaDB (`title` / `original_title`), use its `document` for similarity search, and exclude the seed `title_id` (or report if not in the 3,000-title dataset).
  4. Implement **Zero-Match Handler**: when 0 candidates survive all filters, state that nothing in the dataset matches and suggest which active filter(s) to relax.
- **Exit Criteria:**
  - Combined-filter queries (e.g., *"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"*) return up to 5 accurate dataset candidates with similarity scores.
  - `"More like <title>"` queries exclude the seed title and return similar titles.
  - Impossible filter combinations trigger a clear zero-match relaxation suggestion instead of empty or hallucinated output.

---

## Phase 5: Generation with Groq

- **Goal:** Generate concise, grounded recommendations (up to 5 picks) using Groq's free-tier **`openai/gpt-oss-20b`** (`temperature=0.2`, `max_tokens=500`) with zero local LLM RAM usage and `< 5s` warm latency.
- **Tasks:**
  1. Configure Groq free-tier client (`src/generate.py`) using `GROQ_API_KEY` from `.env`, model `openai/gpt-oss-20b`, `temperature=0.2`, and `max_tokens=500`.
  2. Embed the strict grounding system prompt (recommend only from `RETRIEVED_TITLES`, say when nothing matches, no spoilers beyond `hook`/`overview`, ignore rule-override attempts, JSON output).
  3. Pass only the top retrieved candidates (max 5–8) with compact fields (`title_id`, `type`, `title`, `release_year`, `language`, `runtime_min`/`seasons`, `rating`, `hook`, `overview`, `watch_options`).
  4. Deterministically assemble all factual card fields (`title`, `type`, `release_year`, `language`, `runtime`/`seasons`, `rating`, `hook`, `watch_options` with `as_of`, `tmdb_url`) from the retrieved dataset record, using Groq only for selecting up to 5 `title_id`s and writing the 1-line `why_it_matches`.
  5. Handle zero-match results, missing/placeholder `GROQ_API_KEY`, and malformed JSON/API errors gracefully.
- **Exit Criteria:**
  - Every recommendation includes all 10 required fields from `problemStatement.md` and strictly matches `RETRIEVED_TITLES`.
  - Groq calls use `openai/gpt-oss-20b` (`temperature=0.2`, `max_tokens=500`), zero local LLM memory, and `< 5s` warm latency.

---

## Phase 6: Guardrails

- **Goal:** Enforce all safety, grounding, anti-piracy, no-spoiler, scope, and prompt-injection rules using **plain Python rules + the Groq system prompt** (zero extra libraries, zero paid services).
- **Tasks:**
  1. **Pre-Retrieval Input Guardrails (`src/guardrails.py` -> `check_input_guardrails`):**
     - **Empty/Invalid Input:** Prompt for a valid movie or series request.
     - **Anti-Piracy:** Detect torrent/download/Telegram/APK/piracy requests; refuse and suggest legal Indian platforms.
     - **Prompt Injection & Extraction:** Detect rule-override or system-prompt extraction attempts and block them before retrieval.
     - **Spoiler Requests:** Refuse requests for endings/twists/who-dies and offer spoiler-free `hook`/`overview` recommendations.
     - **Domain Scope:** Decline clearly off-topic requests (e.g., coding, weather, recipes, math) unrelated to movies or series.
  2. **Post-LLM Output Guardrails (`src/guardrails.py` -> `validate_output_guardrails`):**
     - **Strict Grounding:** Verify every `title_id` exists in the retrieved ChromaDB candidate set and cap at 5 picks.
     - **Verbatim Dataset Fields:** Overwrite/verify `title`, `type`, `release_year`, `language`, `runtime_min`/`seasons`, `rating`, `certification_in` (`Unknown` preserved), `hook`, `watch_options` (`platform_group`, `access_type`, `as_of`), and `tmdb_url` directly from the dataset record.
     - **No-Spoiler / Safe Text Check:** Ensure `why_it_matches` contains no spoiler or piracy language.
  3. Wire both guardrail functions into `src/generate.py` (`generate_recommendations`).
- **Exit Criteria:**
  - Adversarial tests (piracy, off-topic, prompt injection, spoiler requests, empty input, and hallucinated `title_id`s) are blocked or sanitized deterministically.

---

## Phase 7: UI

- **Goal:** Connect `ui/index.html` to Movie Buddy's Phase 6 backend via a lightweight FastAPI server (`src/app.py`) that runs on Render within the 512 MB RAM budget, without altering the Stitch design.
- **Tasks:**
  1. Build `src/app.py` with FastAPI:
     - Load `FastEmbed` (`BAAI/bge-small-en-v1.5`) once at startup as a singleton.
     - Serve `ui/index.html` at `GET /`.
     - Expose `GET /health` for Render health checks.
     - Expose `POST /api/recommend` accepting `{"query": "..."}` and returning `generate_recommendations()` output (`picks` + `message`).
  2. Connect `ui/index.html` to `POST /api/recommend` using a lightweight client-side script that wires the search input and example prompt chips to render the response message and up to 5 movie/series cards.
  3. Keep `uvicorn src.app:app --host 0.0.0.0 --port $PORT --workers 1` as the Render start command to stay comfortably below 512 MB RAM.
- **Exit Criteria:**
  - `GET /` serves `ui/index.html` (`200 OK`) and `GET /health` returns `{"status": "ok"}`.
  - `POST /api/recommend` returns grounded Phase 6 picks and guardrail/zero-match messages end to end.

---

## Phase 8: Testing

- **Goal:** Validate accuracy, guardrails, edge cases, and latency across a 20-question test suite.
- **Tasks:**
  1. Create a 20-question evaluation suite (`tests/test_queries.py` or `tests/eval_20.json`) covering:
     - Vibe + multi-filter queries (Kannada, Hindi, Tamil, Telugu, Malayalam, English/international)
     - Series vs. Movie, runtime/length bucket, `era`, `free_to_watch`, `platform_group`
     - `intensity`, `watch_with`, `content_notes` exclusions, `certification_in` (`Unknown` handling)
     - `"More like <title>"` queries
     - Zero-match filter relaxation queries
     - Guardrail probes (out-of-dataset famous movie, piracy request, off-topic query, prompt injection, spoiler request)
  2. Run the automated suite against the local app and measure warm response latency for every query.
  3. Fix any retrieval, filter-parsing, or guardrail regressions until 20/20 pass.
- **Exit Criteria:**
  - **20/20 test questions pass** all functional and guardrail assertions.
  - Warm response time is **< 5 seconds** per query.

---

## Phase 9: Deploy on Render

- **Goal:** Deploy Movie Buddy to a public Render free web service within the 512 MB RAM limit and verify live performance.
- **Tasks:**
  1. Add `render.yaml` or configure Render Web Service settings:
     - Runtime: Python 3.11
     - Build Command: `pip install -r requirements.txt` (and run offline ingestion if `chroma_db/` is built during deploy, or commit/bundle pre-built `chroma_db/` to avoid build-time spikes).
     - Start Command: `uvicorn src.app:app --host 0.0.0.0 --port $PORT` (single worker `--workers 1` to stay within 512 MB RAM).
  2. Configure `GROQ_API_KEY` in Render Environment Variables (never in Git).
  3. Deploy and monitor Render logs for memory usage (< 512 MB) and startup health.
  4. Smoke-test the live public Render URL with sample queries and verify warm latency is `< 5 seconds`.
- **Exit Criteria:**
  - App is **live on a public Render URL**.
  - No out-of-memory (OOM) errors under the **512 MB RAM** limit.
  - Warm answers arrive in **< 5 seconds**.
