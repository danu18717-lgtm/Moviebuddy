import json
from pathlib import Path

import pandas as pd

from src.ingest_clean import run_phase1


def test_phase1_outputs_and_exit_criteria():
    processed_dir = Path("data/processed")
    summary = run_phase1(
        excel_path=Path("data/movie_buddy_starter_3000.xlsx"),
        output_dir=processed_dir,
    )

    # Exit criterion: exactly 3,000 cleaned title records
    assert summary["titles_count"] == 3000
    assert summary["enriched_count"] == 3000
    assert summary["where_to_watch_count"] > 0
    assert summary["data_dictionary_count"] == 46
    assert summary["sources_and_credits_count"] == 5

    titles_df = pd.read_csv(processed_dir / "titles_clean.csv")
    assert len(titles_df) == 3000
    assert titles_df["title_id"].nunique() == 3000

    # EC-01: Empty certification_in must be "Unknown", never NaN/empty
    assert titles_df["certification_in"].isna().sum() == 0
    assert (titles_df["certification_in"].astype(str).str.strip() == "").sum() == 0
    assert "Unknown" in set(titles_df["certification_in"])

    # EC-06: Where to watch uses platform_group, access_type, as_of, region == IN
    watch_df = pd.read_csv(processed_dir / "where_to_watch_clean.csv")
    assert (watch_df["region"] == "IN").all()
    assert watch_df["platform_group"].isna().sum() == 0
    assert watch_df["access_type"].isna().sum() == 0
    assert watch_df["as_of"].isna().sum() == 0

    # Enriched JSONL join check
    with (processed_dir / "titles_enriched.jsonl").open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 3000
    linked = [r for r in records if len(r["watch_options"]) > 0]
    assert len(linked) > 0
    sample_opt = linked[0]["watch_options"][0]
    assert {"platform_group", "access_type", "as_of", "region"}.issubset(sample_opt.keys())
