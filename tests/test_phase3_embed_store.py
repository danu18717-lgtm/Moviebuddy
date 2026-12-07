from pathlib import Path

import chromadb

from src.embed_store import COLLECTION_NAME, DEFAULT_CHROMA_DIR, search_titles


def test_phase3_chroma_persisted_and_queryable():
    assert DEFAULT_CHROMA_DIR.exists(), "data/chroma directory must exist"

    client = chromadb.PersistentClient(path=str(DEFAULT_CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    assert collection.count() == 3000

    hits = search_titles(
        query="family friendly suspense thriller mystery to watch together with family",
        n_results=10,
        chroma_dir=Path(DEFAULT_CHROMA_DIR),
    )
    assert len(hits) > 0
    for hit in hits:
        assert hit["title_id"]
        assert hit["title"]
        assert hit["tmdb_url"].startswith("https://")
        assert isinstance(hit["watch_options"], list) and len(hit["watch_options"]) > 0
