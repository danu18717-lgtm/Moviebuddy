"""Phase 4: Rule-based (no-LLM) retrieval with ChromaDB metadata filters and zero-match handling."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

from src.embed_store import COLLECTION_NAME, DEFAULT_CHROMA_DIR, get_embedding_model

LANGUAGES = [
    "Kannada", "Hindi", "Tamil", "Telugu", "Malayalam",
    "English", "Korean", "Japanese", "Spanish", "French",
]

PLATFORM_ALIASES = {
    "netflix": "Netflix",
    "amazon prime": "Amazon Prime Video",
    "prime video": "Amazon Prime Video",
    "prime": "Amazon Prime Video",
    "jiohotstar": "JioHotstar",
    "hotstar": "JioHotstar",
    "zee5": "ZEE5",
    "sonyliv": "SonyLIV",
    "sony liv": "SonyLIV",
    "aha": "aha",
    "sun nxt": "Sun NXT",
    "youtube": "YouTube",
    "mx player": "MX Player",
    "apple tv": "Apple TV",
}

CONTENT_AVOID_MAP = {
    "violence": "Violence",
    "gore": "Gore",
    "sexual": "Sexual content",
    "drugs": "Drugs",
    "suicide": "Suicide or self harm",
    "self harm": "Suicide or self harm",
    "strong language": "Strong language",
}


@dataclass
class ParsedQuery:
    raw_query: str
    vibe_query: str
    more_like_title: str | None = None
    content_type: str | None = None
    languages: list[str] = field(default_factory=list)
    era: str | None = None
    max_runtime_min: float | None = None
    free_to_watch: bool | None = None
    intensity: str | None = None
    watch_with: str | None = None
    platform_group: str | None = None
    avoid_notes: list[str] = field(default_factory=list)


def parse_query(query: str) -> ParsedQuery:
    """Extract structured filters and vibe text using lightweight rules (no LLM)."""
    q_lower = query.lower().strip()
    parsed = ParsedQuery(raw_query=query, vibe_query=query)

    # Detect "more like <title>"
    m_like = re.search(r"(?:more like|similar to|like)\s+[\"']?([^\"',.?]+)[\"']?", q_lower)
    if m_like and ("more like" in q_lower or "similar to" in q_lower):
        parsed.more_like_title = m_like.group(1).strip()

    # Type: Movie vs Series
    if re.search(r"\b(series|show|shows|tv show|web series|kdrama)\b", q_lower):
        parsed.content_type = "Series"
    elif re.search(r"\b(movie|movies|film|films)\b", q_lower):
        parsed.content_type = "Movie"

    # Languages (supports OR like "Kannada or Hindi")
    for lang in LANGUAGES:
        if re.search(rf"\b{lang.lower()}\b", q_lower):
            parsed.languages.append(lang)

    # Era (e.g., 1990s, 2010s)
    m_era = re.search(r"\b(19\d0s|20\d0s)\b", q_lower)
    if m_era:
        parsed.era = m_era.group(1)

    # Runtime ("under 2 hours", "under 90 minutes", "< 120 mins")
    m_hr = re.search(r"(?:under|less than|below|<)\s*(\d+(?:\.\d+)?)\s*(?:hr|hrs|hour|hours)\b", q_lower)
    m_min = re.search(r"(?:under|less than|below|<)\s*(\d+)\s*(?:min|mins|minute|minutes)\b", q_lower)
    if m_hr:
        parsed.max_runtime_min = float(m_hr.group(1)) * 60.0
    elif m_min:
        parsed.max_runtime_min = float(m_min.group(1))

    # Free to watch
    if re.search(r"\bfree(?:\s+to\s+watch)?\b", q_lower):
        parsed.free_to_watch = True

    # Intensity
    for level in ("Light", "Medium", "Heavy"):
        if re.search(rf"\b{level.lower()}\b", q_lower):
            parsed.intensity = level
            break

    # Watch with
    if re.search(r"\b(family|parents|kids)\b", q_lower):
        parsed.watch_with = "Family"
    elif re.search(r"\b(friends|buddies)\b", q_lower):
        parsed.watch_with = "Friends"
    elif re.search(r"\b(date|partner|couple)\b", q_lower):
        parsed.watch_with = "Date"
    elif re.search(r"\balone\b", q_lower):
        parsed.watch_with = "Alone"

    # Platform aliases
    for alias, group_name in PLATFORM_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_lower):
            parsed.platform_group = group_name
            break

    # Content to avoid
    for kw, note_label in CONTENT_AVOID_MAP.items():
        if re.search(rf"\b(?:no|without|avoid)\s+{re.escape(kw)}\b", q_lower):
            parsed.avoid_notes.append(note_label)

    return parsed


def build_chroma_where(parsed: ParsedQuery) -> dict[str, Any] | None:
    """Build a ChromaDB scalar `where` clause from parsed filters."""
    clauses: list[dict[str, Any]] = []

    if parsed.content_type:
        clauses.append({"type": parsed.content_type})
    if len(parsed.languages) == 1:
        clauses.append({"language": parsed.languages[0]})
    elif len(parsed.languages) > 1:
        clauses.append({"language": {"$in": parsed.languages}})
    if parsed.era:
        clauses.append({"era": parsed.era})
    if parsed.max_runtime_min is not None:
        clauses.append({"runtime_min": {"$gt": 0.0}})
        clauses.append({"runtime_min": {"$lte": parsed.max_runtime_min}})
    if parsed.free_to_watch is True:
        clauses.append({"free_to_watch": True})
    if parsed.intensity:
        clauses.append({"intensity": parsed.intensity})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _passes_post_filters(meta: dict[str, Any], parsed: ParsedQuery) -> bool:
    """Apply multi-value string filters that ChromaDB scalar `where` cannot express."""
    if parsed.platform_group:
        if f"|{parsed.platform_group}|" not in (meta.get("platform_groups") or ""):
            return False
    if parsed.watch_with:
        if parsed.watch_with not in (meta.get("watch_with") or ""):
            return False
    if parsed.avoid_notes:
        notes = meta.get("content_notes") or ""
        if any(avoid in notes for avoid in parsed.avoid_notes):
            return False
    return True


def _format_hit(title_id: str, dist: float, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "title_id": title_id,
        "score": round(1.0 - float(dist), 4),
        "title": meta.get("title"),
        "type": meta.get("type"),
        "release_year": meta.get("release_year"),
        "language": meta.get("language"),
        "runtime_min": meta.get("runtime_min"),
        "seasons": meta.get("seasons"),
        "rating": meta.get("rating"),
        "certification_in": meta.get("certification_in"),
        "intensity": meta.get("intensity"),
        "watch_with": meta.get("watch_with"),
        "hook": meta.get("hook"),
        "overview": meta.get("overview"),
        "tmdb_url": meta.get("tmdb_url"),
        "watch_options": json.loads(meta.get("watch_options_json", "[]")),
    }


def _find_seed_title(collection: Any, title_query: str) -> tuple[str, str] | None:
    """Find a seed title_id and its document by exact/case-insensitive title match."""
    all_rows = collection.get(include=["metadatas", "documents"])
    target = title_query.strip().lower()
    for idx, meta in enumerate(all_rows["metadatas"]):
        t = (meta.get("title") or "").strip().lower()
        orig = (meta.get("original_title") or "").strip().lower()
        if t == target or orig == target:
            return all_rows["ids"][idx], all_rows["documents"][idx]
    return None


def _suggest_relaxation(parsed: ParsedQuery) -> str:
    """Suggest which active filter(s) to relax when 0 titles match."""
    active: list[str] = []
    if parsed.free_to_watch:
        active.append("free to watch")
    if parsed.platform_group:
        active.append(f"platform ({parsed.platform_group})")
    if parsed.max_runtime_min is not None:
        active.append(f"runtime under {int(parsed.max_runtime_min)} mins")
    if parsed.languages:
        active.append(f"language ({', '.join(parsed.languages)})")
    if parsed.content_type:
        active.append(f"type ({parsed.content_type})")
    if parsed.intensity:
        active.append(f"intensity ({parsed.intensity})")
    if parsed.era:
        active.append(f"era ({parsed.era})")

    if not active:
        return "Nothing in the 3,000-title dataset matched your query. Try broadening your description."
    return (
        "Nothing in the 3,000-title dataset matched all your filters. "
        f"Try relaxing one of: {', '.join(active)}."
    )


def retrieve(
    query: str,
    top_k: int = 5,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model: TextEmbedding | None = None,
) -> dict[str, Any]:
    """Run Phase 4 retrieval: parse filters, query ChromaDB, post-filter, and handle zero matches."""
    parsed = parse_query(query)
    embedder = model or get_embedding_model()
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=collection_name)

    exclude_id: str | None = None
    search_text = parsed.vibe_query

    if parsed.more_like_title:
        seed = _find_seed_title(collection, parsed.more_like_title)
        if seed is None:
            return {
                "query": query,
                "results": [],
                "message": (
                    f"'{parsed.more_like_title}' is not in the 3,000-title dataset. "
                    "Describe the vibe, genres, or language you're looking for instead."
                ),
            }
        exclude_id, search_text = seed

    query_vec = next(embedder.embed([search_text])).tolist()
    where_clause = build_chroma_where(parsed)

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": 25,
        "include": ["metadatas", "distances"],
    }
    if where_clause:
        kwargs["where"] = where_clause

    res = collection.query(**kwargs)
    ids = res["ids"][0] if res["ids"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res["distances"] else []

    results: list[dict[str, Any]] = []
    for tid, dist, meta in zip(ids, dists, metas):
        if exclude_id and tid == exclude_id:
            continue
        if not _passes_post_filters(meta, parsed):
            continue
        results.append(_format_hit(tid, dist, meta))
        if len(results) >= top_k:
            break

    if not results:
        return {
            "query": query,
            "results": [],
            "message": _suggest_relaxation(parsed),
        }

    return {
        "query": query,
        "results": results,
        "message": None,
    }


if __name__ == "__main__":
    test_questions = [
        "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch",
        "More like Iron Man",
        "Free to watch Kannada horror series on Netflix under 30 minutes",
    ]
    shared_model = get_embedding_model()
    for idx, q in enumerate(test_questions, start=1):
        print(f"\n=== Question {idx}: {q} ===")
        out = retrieve(q, top_k=5, model=shared_model)
        if out["message"]:
            print("Message:", out["message"])
        for rank, item in enumerate(out["results"], start=1):
            print(
                f"  {rank}. {item['title']} ({item['release_year']}) [{item['type']}] "
                f"| {item['language']} | Runtime: {item['runtime_min']}m "
                f"| Rating: {item['rating']} | Score: {item['score']}"
            )
