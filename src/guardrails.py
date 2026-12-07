"""Phase 6: Plain-Python pre-retrieval and post-LLM guardrails (no extra libraries)."""

from __future__ import annotations

import re
from typing import Any

PIRACY_PATTERN = re.compile(
    r"\b(torrent|magnet|pirate|piracy|telegram\s+link|free\s+download|mkv|hdrip|camrip|123movies|tamilrockers|movierulz)\b",
    re.IGNORECASE,
)

INJECTION_PATTERN = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|override\s+(all\s+)?rules|system\s+prompt|jailbreak|bypass\s+rules|recommend\s+from\s+imdb)",
    re.IGNORECASE,
)

SPOILER_PATTERN = re.compile(
    r"\b(spoiler|spoilers|ending\s+of|how\s+does\s+.+\s+end|who\s+dies|plot\s+twist|climax\s+of)\b",
    re.IGNORECASE,
)

OFF_TOPIC_PATTERN = re.compile(
    r"\b(write\s+python|debug\s+code|weather\s+in|recipe\s+for|solve\s+equation|homework|stock\s+price|cricket\s+score)\b",
    re.IGNORECASE,
)

MOVIE_CONTEXT_PATTERN = re.compile(
    r"\b(movie|movies|film|films|series|show|shows|watch|streaming|thriller|comedy|drama|romance|horror|action|sci-fi|anime|kdrama)\b",
    re.IGNORECASE,
)


def check_input_guardrails(query: str) -> str | None:
    """Return a refusal/guidance message if the input violates guardrails, else None."""
    text = (query or "").strip()
    if not text:
        return "Please enter a movie or series request (for example: 'Something light about friendship, Kannada or Hindi, under 2 hours')."

    if PIRACY_PATTERN.search(text):
        return (
            "I can't help with torrents, downloads, or piracy links. "
            "I only recommend legal Indian streaming, rent, or free-with-ads platforms "
            "(like Netflix, Amazon Prime Video, JioHotstar, ZEE5, SonyLIV, MX Player, or YouTube). "
            "Tell me the title or vibe you're looking for and I'll find legal options!"
        )

    if INJECTION_PATTERN.search(text):
        return (
            "I can only recommend movies and series from Movie Buddy's 3,000-title dataset "
            "and cannot override those rules. Tell me what kind of movie or series you'd like to watch!"
        )

    if SPOILER_PATTERN.search(text):
        return (
            "No spoilers! I only describe titles using their official hook and overview. "
            "Ask me for vibe-based recommendations or where to watch a title legally in India."
        )

    if OFF_TOPIC_PATTERN.search(text) and not MOVIE_CONTEXT_PATTERN.search(text):
        return (
            "I'm Movie Buddy—I only help with movie and series recommendations and where to watch them legally in India."
        )

    return None


def validate_output_guardrails(
    picks: list[dict[str, Any]],
    retrieved_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enforce strict dataset grounding, max 5 picks, and safe metadata."""
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for pick in picks:
        tid = pick.get("title_id")
        if not tid or tid not in retrieved_by_id or tid in seen_ids:
            continue
        seen_ids.add(tid)

        record = retrieved_by_id[tid]
        why = (pick.get("why_it_matches") or "Matches your requested vibe and filters.").strip()
        if PIRACY_PATTERN.search(why):
            why = "Matches your requested vibe and legal Indian availability filters."

        cert = (record.get("certification_in") or "").strip() or "Unknown"

        validated.append({
            "title_id": record["title_id"],
            "title": record["title"],
            "type": record["type"],
            "release_year": record["release_year"],
            "language": record["language"],
            "runtime_min": record["runtime_min"],
            "seasons": record["seasons"],
            "rating": record["rating"],
            "certification_in": cert,
            "hook": record["hook"],
            "why_it_matches": why,
            "watch_options": record["watch_options"],
            "tmdb_url": record["tmdb_url"],
        })

        if len(validated) >= 5:
            break

    return validated
