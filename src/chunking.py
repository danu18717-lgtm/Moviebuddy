"""Phase 2: Build 1-entity-per-chunk documents and ChromaDB-safe metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_ENRICHED_PATH = Path("data/processed/titles_enriched.jsonl")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")


def _safe_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    text = str(val).strip()
    return text if text else default


def _safe_int(val: Any, default: int = -1) -> int:
    if val is None:
        return default
    return int(val)


def _safe_float(val: Any, default: float = -1.0) -> float:
    if val is None:
        return default
    return float(val)


def build_enriched_document(record: dict[str, Any]) -> str:
    """Enrich search_text with vibe and credit fields while staying well within 512 tokens."""
    base_text = _safe_str(record.get("search_text"))
    if not base_text:
        # Fallback if search_text were ever empty (EC-02)
        parts = [
            f"{_safe_str(record.get('title'))} ({_safe_str(record.get('release_year'))}).",
            f"{_safe_str(record.get('language'))} {_safe_str(record.get('type'))}.",
            f"Genres: {_safe_str(record.get('genres'))}." if record.get("genres") else "",
            f"Keywords: {_safe_str(record.get('keywords'))}." if record.get("keywords") else "",
            _safe_str(record.get("hook")),
            _safe_str(record.get("overview")),
        ]
        base_text = " ".join(p for p in parts if p)

    extras: list[str] = []
    for label, key in (
        ("Mood", "mood"),
        ("Themes", "themes"),
        ("Intensity", "intensity"),
        ("Watch with", "watch_with"),
        ("Director/Creator", "director_or_creator"),
        ("Cast", "top_cast"),
    ):
        val = _safe_str(record.get(key))
        if val:
            extras.append(f"{label}: {val}.")

    if not extras:
        return base_text
    return f"{base_text} {' '.join(extras)}"


def build_metadata(record: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Build a flat ChromaDB-compatible metadata dict (str, int, float, bool only)."""
    watch_options = record.get("watch_options") or []
    platform_groups = sorted({
        _safe_str(opt.get("platform_group"))
        for opt in watch_options
        if _safe_str(opt.get("platform_group"))
    })
    access_types = sorted({
        _safe_str(opt.get("access_type"))
        for opt in watch_options
        if _safe_str(opt.get("access_type"))
    })

    return {
        "title_id": _safe_str(record.get("title_id")),
        "type": _safe_str(record.get("type")),
        "title": _safe_str(record.get("title")),
        "original_title": _safe_str(record.get("original_title")),
        "language": _safe_str(record.get("language")),
        "industry": _safe_str(record.get("industry")),
        "origin_country": _safe_str(record.get("origin_country")),
        "release_year": _safe_int(record.get("release_year")),
        "era": _safe_str(record.get("era")),
        "runtime_min": _safe_float(record.get("runtime_min")),
        "length_bucket": _safe_str(record.get("length_bucket")),
        "seasons": _safe_int(record.get("seasons")),
        "episodes": _safe_int(record.get("episodes")),
        "binge_hours": _safe_float(record.get("binge_hours")),
        "status": _safe_str(record.get("status")),
        "certification_in": _safe_str(record.get("certification_in"), default="Unknown"),
        "genres": _safe_str(record.get("genres")),
        "mood": _safe_str(record.get("mood")),
        "themes": _safe_str(record.get("themes")),
        "intensity": _safe_str(record.get("intensity")),
        "watch_with": _safe_str(record.get("watch_with")),
        "content_notes": _safe_str(record.get("content_notes")),
        "director_or_creator": _safe_str(record.get("director_or_creator")),
        "top_cast": _safe_str(record.get("top_cast")),
        "hook": _safe_str(record.get("hook")),
        "overview": _safe_str(record.get("overview")),
        "rating": _safe_float(record.get("rating")),
        "vote_count": _safe_int(record.get("vote_count")),
        "popularity": _safe_float(record.get("popularity")),
        "free_to_watch": bool(record.get("free_to_watch", False)),
        "has_plot": bool(record.get("has_plot", False)),
        "platform_groups": f"|{'|'.join(platform_groups)}|" if platform_groups else "",
        "access_types": f"|{'|'.join(access_types)}|" if access_types else "",
        "streaming_in": _safe_str(record.get("streaming_in")),
        "watch_page_url": _safe_str(record.get("watch_page_url")),
        "poster_url": _safe_str(record.get("poster_url")),
        "tmdb_url": _safe_str(record.get("tmdb_url")),
        "imdb_url": _safe_str(record.get("imdb_url")),
        "data_as_of": _safe_str(record.get("data_as_of")),
        "watch_options_json": json.dumps(watch_options, ensure_ascii=False),
    }


def record_to_chunk(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one enriched title record into a single chunk."""
    return {
        "id": _safe_str(record.get("title_id")),
        "document": build_enriched_document(record),
        "metadata": build_metadata(record),
    }


def run_phase2(
    input_path: Path = DEFAULT_ENRICHED_PATH,
    output_path: Path = DEFAULT_CHUNKS_PATH,
) -> dict[str, Any]:
    """Read titles_enriched.jsonl, build 1 chunk per title_id, and save chunks.jsonl."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, Any]] = []

    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            chunks.append(record_to_chunk(record))

    with output_path.open("w", encoding="utf-8") as fout:
        for chunk in chunks:
            fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    word_counts = [len(c["document"].split()) for c in chunks]
    return {
        "chunk_count": len(chunks),
        "min_words": min(word_counts),
        "max_words": max(word_counts),
        "sample_chunks": chunks[:2],
    }


if __name__ == "__main__":
    summary = run_phase2()
    print(f"Total chunks: {summary['chunk_count']}")
    print(f"Word count range: {summary['min_words']} - {summary['max_words']} words")
    for idx, ch in enumerate(summary["sample_chunks"], start=1):
        print(f"\n=== Sample Chunk {idx} ===")
        print(json.dumps(ch, indent=2, ensure_ascii=False))
