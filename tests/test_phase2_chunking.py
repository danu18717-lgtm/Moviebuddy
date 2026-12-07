import json
from pathlib import Path

from src.chunking import run_phase2


def test_phase2_chunks_and_exit_criteria():
    chunks_path = Path("data/processed/chunks.jsonl")
    summary = run_phase2(
        input_path=Path("data/processed/titles_enriched.jsonl"),
        output_path=chunks_path,
    )

    assert summary["chunk_count"] == 3000
    assert summary["max_words"] < 350

    seen_ids = set()
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            cid = chunk["id"]
            assert cid and cid == chunk["metadata"]["title_id"]
            assert cid not in seen_ids
            seen_ids.add(cid)

            doc = chunk["document"]
            assert isinstance(doc, str) and len(doc.strip()) > 0

            meta = chunk["metadata"]
            assert meta["certification_in"] != ""
            for k, v in meta.items():
                assert isinstance(v, (str, int, float, bool)), (
                    f"Metadata key {k} has invalid Chroma type {type(v)}"
                )

            watch_opts = json.loads(meta["watch_options_json"])
            assert isinstance(watch_opts, list) and len(watch_opts) > 0
            assert {"platform_group", "access_type", "as_of"}.issubset(watch_opts[0].keys())

    assert len(seen_ids) == 3000
