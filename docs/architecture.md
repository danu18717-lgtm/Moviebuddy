# Movie Buddy — System Architecture

Movie Buddy is split into two decoupled pipelines:
1. **Offline Ingestion Pipeline** — Processes `data/movie_buddy_starter_3000.xlsx` once (at build/setup time), generates ONNX embeddings with FastEmbed, and persists vectors + structured metadata into a local ChromaDB store.
2. **Online Retrieval & Generation Pipeline** — Handles live user queries under Render's **512 MB RAM** and **< 5s warm latency** constraints using ChromaDB filtered search, Groq free-tier inference, and strict input/output guardrails.

---

## 1. High-Level System Overview

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion (Build / Setup)"]
        XLSX["Excel Dataset<br/>data/movie_buddy_starter_3000.xlsx"] --> INGEST["Ingestion & Cleaning<br/>Python 3.11"]
        INGEST --> EMB_OFF["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
        EMB_OFF --> CHROMA[("ChromaDB<br/>Local Persistent Store")]
    end

    subgraph ONLINE["Online Runtime (Render Free Web Service - 512 MB RAM)"]
        UI["Web Chat UI<br/>Cards + TMDB/JustWatch Footer"] --> GUARD_IN["Input Guardrails<br/>Scope, Anti-Piracy, Injection"]
        GUARD_IN --> PARSER["Filter & Vibe Extractor<br/>Groq LLM / Rules"]
        PARSER --> EMB_ON["FastEmbed ONNX<br/>Query Embedding"]
        EMB_ON --> RETRIEVE["ChromaDB Retriever<br/>Metadata Filter + Vector Search"]
        CHROMA -.->|"Loaded at startup"| RETRIEVE
        RETRIEVE --> GEN["Grounded Generator<br/>Groq Free Tier LLM"]
        GEN --> GUARD_OUT["Output Validator<br/>Dataset Grounding + No Spoilers"]
        GUARD_OUT --> UI
    end
```

---

## 2. Offline Ingestion Pipeline

The offline pipeline transforms the static Excel workbook into an indexed, filterable vector store without requiring PyTorch or `sentence-transformers`.

```mermaid
flowchart TD
    START["Load Excel Workbook<br/>data/movie_buddy_starter_3000.xlsx"] --> READ_T["Read Titles Sheet<br/>3,000 rows x 39 cols"]
    START --> READ_W["Read Where to watch Sheet<br/>8,886 rows x 7 cols"]

    READ_T --> CLEAN_T["Clean Titles<br/>Empty certification_in -> Unknown<br/>Normalize booleans & numerics"]
    READ_W --> CLEAN_W["Clean Where to watch<br/>Use platform_group for filters<br/>Keep access_type & as_of"]

    CLEAN_T --> JOIN["Join on title_id<br/>Attach IN streaming platforms,<br/>access_type, & as_of per title"]
    CLEAN_W --> JOIN

    JOIN --> DOC["Build Vector Document<br/>Text = search_text<br/>1 document per title_id"]
    JOIN --> META["Build Chroma Metadata<br/>type, language, industry, release_year,<br/>era, runtime_min, length_bucket, seasons,<br/>binge_hours, certification_in, intensity,<br/>watch_with, content_notes, free_to_watch,<br/>platform_group, rating, tmdb_url, as_of"]

    DOC --> EMBED["Embed with FastEmbed (ONNX)<br/>Model: BAAI/bge-small-en-v1.5<br/>No PyTorch / No sentence-transformers"]
    META --> STORE["Persist to ChromaDB<br/>Local disk collection"]
    EMBED --> STORE
```

### Offline Design Decisions
- **One Document per Title (`title_id`):** Each of the 3,000 rows in `Titles` already provides a pre-curated `search_text` column combining title, year, language, genres, keywords, hook, and overview. Storing one chunk per `title_id` avoids fragmented context and keeps the index compact (~3,000 vectors).
- **Denormalized Watch Metadata:** `Where to watch` rows (8,886 entries) are aggregated by `title_id` into structured metadata/payloads (using `platform_group`, `access_type`, and `as_of`) so online retrieval can filter by platform or `free_to_watch` and display exact availability without re-reading the Excel file at runtime.
- **Certificate & Quality Hygiene:** Empty `certification_in` values are explicitly stored as `"Unknown"`. `has_plot` is retained so titles lacking an English plot are handled gracefully.

---

## 3. Online Retrieval & Generation Pipeline

The online pipeline processes natural language requests, enforces all guardrails, retrieves candidates from ChromaDB, and formats up to 5 grounded recommendations.

```mermaid
flowchart TD
    REQ["User Natural Language Query"] --> G_IN{"Input Guardrails<br/>Movies/series only?<br/>No piracy? No prompt injection?"}

    G_IN -->|"Blocked"| REFUSE["Safe Refusal Response<br/>Decline off-topic / piracy<br/>Suggest legal platforms if piracy"]
    G_IN -->|"Allowed"| EXTRACT["Extract Query Intent<br/>Structured filters + vibe text<br/>Detect 'more like title'"]

    EXTRACT --> SIM_CHECK{"Is 'more like title'<br/>query?"}
    SIM_CHECK -->|"Yes"| LOOKUP["Lookup Seed Title in ChromaDB<br/>Use seed overview/search_text<br/>Exclude seed title_id"]
    SIM_CHECK -->|"No"| Q_EMB["Embed Vibe Query<br/>FastEmbed BAAI/bge-small-en-v1.5"]

    LOOKUP --> SEARCH["ChromaDB Filtered Search<br/>Apply where-clause filters +<br/>top-K cosine similarity"]
    Q_EMB --> SEARCH

    SEARCH --> HIT_CHECK{"Candidates<br/>found > 0?"}
    HIT_CHECK -->|"No"| RELAX["Zero-Match Handler<br/>State no exact match exists<br/>Suggest which filter to relax"]
    HIT_CHECK -->|"Yes"| LLM["Groq Free Tier LLM<br/>Select up to 5 picks<br/>Generate 1-line 'why it matches'<br/>Strictly hook + overview only"]

    LLM --> G_OUT["Output Validator<br/>Verify title_id in retrieved set<br/>Verify platform, access_type, as_of, tmdb_url<br/>Enforce no spoilers"]
    G_OUT --> CARDS["Render UI Cards (up to 5)<br/>+ TMDB & JustWatch Footer"]
```

### Online Component Responsibilities

| Component | Responsibility | Constraints |
| --- | --- | --- |
| **Input Guardrails** | Reject non-movie/series queries, refuse piracy requests (torrents, downloads, free links to paid films), and ignore prompt-injection attempts to override rules. | Must execute before retrieval/generation to save latency and tokens. |
| **Filter & Vibe Extractor** | Parse structured constraints (`language`, `industry`, `type`, `era`/`release_year`, `runtime_min`/`length_bucket`, `seasons`/`binge_hours`, `platform_group`, `free_to_watch`, `certification_in`, `intensity`, `watch_with`, `content_notes` exclusions) and isolate semantic vibe text. | Empty `certification_in` must never be assumed safe or unsafe (`Unknown`). |
| **ChromaDB Retriever** | Run metadata-filtered vector similarity search; for *"more like `<title>`"*, resolve the seed title's embedding/text and exclude the seed from results. | Local persistent ChromaDB; zero external API calls. |
| **Zero-Match Handler** | When filtered search returns 0 titles, inspect active filters and suggest which constraint to relax (e.g., runtime, platform, or language). | Never fall back to ungrounded LLM knowledge. |
| **Groq Grounded Generator** | Format up to 5 picks using only retrieved metadata, `hook`, `overview`, `Where to watch` entries (`platform_group`, `access_type`, `as_of`), and `tmdb_url`. | Groq free tier; secrets in `.env`; no spoilers beyond `hook`/`overview`. |
| **Output Validator** | Cross-check every returned title, year, rating, platform, `access_type`, `as_of`, and `tmdb_url` against the retrieved dataset records. | Guarantees zero hallucinated titles or platforms. |

---

## 4. Runtime, Memory & Deployment Constraints (Render Free Tier)

| Constraint | Target / Limit | Architectural Mitigation |
| --- | --- | --- |
| **RAM** | **512 MB** (Render free web service) | Use `FastEmbed` ONNX runtime (`BAAI/bge-small-en-v1.5`) instead of PyTorch/`sentence-transformers`; load a single FastEmbed instance and ChromaDB client at app startup. |
| **Latency** | **< 5 seconds** once warm | Pre-compute all 3,000 title embeddings offline; keep online work to 1 query embedding + 1 ChromaDB lookup + 1 Groq API call. |
| **Cost & APIs** | **Free tools only** | Python 3.11, FastEmbed (MIT), ChromaDB (local), Groq free tier, Render free tier. No scraping, no user accounts, no watch history, no paid APIs. |
| **Attribution** | Required UI footer | Display: *"This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch."* |
