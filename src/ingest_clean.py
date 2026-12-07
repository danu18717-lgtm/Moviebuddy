"""Phase 1: Load and clean all sheets from movie_buddy_starter_3000.xlsx."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_EXCEL_PATH = Path("data/movie_buddy_starter_3000.xlsx")
DEFAULT_PROCESSED_DIR = Path("data/processed")

BOOL_TRUE_VALUES = {"1", "true", "yes", "y"}


def _clean_str(val: Any, default: str = "") -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    text = str(val).strip()
    return text if text and text.lower() != "nan" else default


def _clean_bool(val: Any) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    return str(val).strip().lower() in BOOL_TRUE_VALUES


def _clean_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return None
    return int(round(float(text)))


def _clean_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return None
    return float(text)


def clean_titles(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Titles sheet according to the Data dictionary."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    str_cols = [
        "title_id", "type", "title", "original_title", "language", "industry",
        "origin_country", "era", "length_bucket", "status", "genres", "keywords",
        "mood", "themes", "intensity", "watch_with", "content_notes", "hook",
        "overview", "director_or_creator", "top_cast", "streaming_in",
        "watch_page_url", "poster_url", "tmdb_url", "imdb_url", "search_text",
        "data_as_of",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].apply(_clean_str)

    # Empty certification_in must be treated as "Unknown" (EC-01)
    df["certification_in"] = df["certification_in"].apply(
        lambda v: _clean_str(v, default="Unknown")
    )

    for col in ("release_year", "seasons", "episodes", "vote_count"):
        if col in df.columns:
            df[col] = df[col].apply(_clean_int).astype("Int64")

    for col in ("runtime_min", "binge_hours", "rating", "popularity"):
        if col in df.columns:
            df[col] = df[col].apply(_clean_float)

    for col in ("free_to_watch", "has_plot"):
        if col in df.columns:
            df[col] = df[col].apply(_clean_bool)

    df = df[df["title_id"] != ""].drop_duplicates(subset=["title_id"]).reset_index(drop=True)
    return df


def clean_where_to_watch(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Where to watch sheet, preserving platform_group, access_type, and as_of."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in ("title_id", "title", "platform", "platform_group", "access_type", "region", "as_of"):
        if col in df.columns:
            df[col] = df[col].apply(_clean_str)

    # Keep only India availability rows
    df = df[df["region"].str.upper() == "IN"].copy()

    # Fallback to platform if platform_group is empty
    df["platform_group"] = df.apply(
        lambda r: r["platform_group"] or r["platform"], axis=1
    )

    df = (
        df[df["title_id"] != ""]
        .drop_duplicates(subset=["title_id", "platform_group", "access_type", "region"])
        .reset_index(drop=True)
    )
    return df


def clean_generic_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """Trim column names and string values for reference sheets."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].apply(_clean_str)
    return df.dropna(how="all").reset_index(drop=True)


def build_enriched_records(titles_df: pd.DataFrame, watch_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Join Where to watch entries onto each Title record by title_id."""
    watch_grouped: dict[str, list[dict[str, str]]] = {}
    for row in watch_df.to_dict(orient="records"):
        tid = row["title_id"]
        watch_grouped.setdefault(tid, []).append({
            "platform_group": row["platform_group"],
            "platform": row["platform"],
            "access_type": row["access_type"],
            "region": row["region"],
            "as_of": row["as_of"],
        })

    records: list[dict[str, Any]] = []
    for row in titles_df.to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                cleaned[k] = None
            elif hasattr(v, "item"):
                cleaned[k] = v.item()
            else:
                cleaned[k] = v
        cleaned["watch_options"] = watch_grouped.get(cleaned["title_id"], [])
        records.append(cleaned)
    return records


def run_phase1(
    excel_path: Path = DEFAULT_EXCEL_PATH,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Load all 4 sheets from the Excel workbook, clean them, and save to data/processed."""
    output_dir.mkdir(parents=True, exist_ok=True)

    sheets = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl")

    titles_df = clean_titles(sheets["Titles"])
    watch_df = clean_where_to_watch(sheets["Where to watch"])
    dict_df = clean_generic_sheet(sheets["Data dictionary"])
    credits_df = clean_generic_sheet(sheets["Sources and credits"])

    titles_df.to_csv(output_dir / "titles_clean.csv", index=False)
    watch_df.to_csv(output_dir / "where_to_watch_clean.csv", index=False)
    dict_df.to_csv(output_dir / "data_dictionary_clean.csv", index=False)
    credits_df.to_csv(output_dir / "sources_and_credits_clean.csv", index=False)

    enriched = build_enriched_records(titles_df, watch_df)
    jsonl_path = output_dir / "titles_enriched.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in enriched:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "titles_count": len(titles_df),
        "where_to_watch_count": len(watch_df),
        "data_dictionary_count": len(dict_df),
        "sources_and_credits_count": len(credits_df),
        "enriched_count": len(enriched),
        "titles_sample": titles_df[
            ["title_id", "type", "title", "language", "release_year", "certification_in", "free_to_watch"]
        ].head(5),
        "watch_sample": watch_df.head(5),
    }


if __name__ == "__main__":
    summary = run_phase1()
    print("=== Row Counts ===")
    print(f"Titles:              {summary['titles_count']}")
    print(f"Where to watch:      {summary['where_to_watch_count']}")
    print(f"Data dictionary:     {summary['data_dictionary_count']}")
    print(f"Sources and credits: {summary['sources_and_credits_count']}")
    print(f"Enriched JSONL:      {summary['enriched_count']}")
    print("\n=== Titles Sample (5 rows) ===")
    print(summary["titles_sample"].to_string(index=False))
    print("\n=== Where to watch Sample (5 rows) ===")
    print(summary["watch_sample"].to_string(index=False))
