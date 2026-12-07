"""Phase 3: Embed chunks with FastEmbed (BAAI/bge-small-en-v1.5) and store in ChromaDB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DEFAULT_CHROMA_DIR = Path("data/chroma")
COLLECTION_NAME = "movie_buddy_titles"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load all chunks from data/processed/chunks.jsonl."""
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> TextEmbedding:
    """Initialize FastEmbed ONNX model on CPU."""
    return TextEmbedding(model_name=model_name)


def build_chroma_store(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 100,
    reset: bool = True,
) -> dict[str, Any]:
    """Embed all chunks offline and persist them to ChromaDB under data/chroma/."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(chunks_path)
    model = get_embedding_model()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [c["id"] for c in batch]
        docs = [c["document"] for c in batch]
        metas = [c["metadata"] for c in batch]
        embeddings = [vec.tolist() for vec in model.embed(docs)]
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metas,
        )

    # Reload from disk to verify persistence
    reloaded_client = chromadb.PersistentClient(path=str(chroma_dir))
    reloaded_col = reloaded_client.get_collection(name=collection_name)
    return {
        "chroma_dir": str(chroma_dir),
        "collection_name": collection_name,
        "count": reloaded_col.count(),
    }


def search_titles(
    query: str,
    n_results: int = 5,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    where: dict[str, Any] | None = None,
    model: TextEmbedding | None = None,
) -> list[dict[str, Any]]:
    """Query ChromaDB with a FastEmbed vector and optional metadata filter."""
    embedder = model or get_embedding_model()
    query_vec = next(embedder.embed([query])).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=collection_name)

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": n_results,
        "include": ["metadatas", "distances", "documents"],
    }
    if where:
        kwargs["where"] = where

    res = collection.query(**kwargs)
    hits: list[dict[str, Any]] = []
    for idx in range(len(res["ids"][0])):
        meta = res["metadatas"][0][idx]
        dist = res["distances"][0][idx]
        hits.append({
            "title_id": res["ids"][0][idx],
            "score": round(1.0 - float(dist), 4),
            "title": meta.get("title"),
            "type": meta.get("type"),
            "release_year": meta.get("release_year"),
            "language": meta.get("language"),
            "runtime_min": meta.get("runtime_min"),
            "seasons": meta.get("seasons"),
            "rating": meta.get("rating"),
            "certification_in": meta.get("certification_in"),
            "genres": meta.get("genres"),
            "watch_with": meta.get("watch_with"),
            "intensity": meta.get("intensity"),
            "hook": meta.get("hook"),
            "tmdb_url": meta.get("tmdb_url"),
            "watch_options": json.loads(meta.get("watch_options_json", "[]")),
        })
    return hits


if __name__ == "__main__":
    build_info = build_chroma_store()
    print(
        f"Persisted ChromaDB at '{build_info['chroma_dir']}' "
        f"(collection='{build_info['collection_name']}', count={build_info['count']})"
    )

    print("\n=== Sample Search: Family Thriller (watch_with includes Family, Thriller vibe) ===")
    raw_hits = search_titles(
        query="family friendly suspense thriller mystery to watch together with family, no gore",
        n_results=15,
    )
    family_thrillers = [
        h for h in raw_hits
        if "Family" in (h.get("watch_with") or "")
        and "Thriller" in (h.get("genres") or "")
    ][:5]

    for rank, item in enumerate(family_thrillers, start=1):
        platforms = ", ".join(
            f"{w['platform_group']} ({w['access_type']}, as of {w['as_of']})"
            for w in item["watch_options"]
        )
        print(
            f"{rank}. {item['title']} ({item['release_year']}) [{item['type']}] "
            f"| {item['language']} | Cert: {item['certification_in']} "
            f"| Rating: {item['rating']} | Score: {item['score']}\n"
            f"   Genres: {item['genres']} | Watch with: {item['watch_with']}\n"
            f"   Hook: {item['hook']}\n"
            f"   Where to watch (IN): {platforms}\n"
            f"   TMDB: {item['tmdb_url']}"
        )
