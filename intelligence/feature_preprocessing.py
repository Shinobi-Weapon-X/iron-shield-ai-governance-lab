from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vcdb_normalized.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

ANALYTICAL_FILE = (
    OUTPUT_DIR / "iron_shield_analytical_dataset.csv"
)

NARRATIVE_FILE = (
    OUTPUT_DIR / "iron_shield_narrative_corpus.csv"
)

MANIFEST_FILE = (
    OUTPUT_DIR / "iron_shield_preprocessing_manifest.json"
)

REQUIRED_FIELDS = [
    "source_record_id",
    "source_row_number",
    "incident_id",
    "jurisdiction",
    "victim.industry.name",
    "victim.industry",
    "incident_date",
    "summary",
    "duplicate_incident_id",
]


def sha256_file(file_path):
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nIRON SHIELD | FEATURE PREPROCESSING")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load and inspect source dataset
    # --------------------------------------------------

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
        dtype={"victim.industry": str},
    )

    missing_fields = [
        field
        for field in REQUIRED_FIELDS
        if field not in df.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required source fields: {missing_fields}"
        )

    original_records = len(df)

    if df["source_record_id"].isna().any():
        raise ValueError(
            "Source record IDs contain missing values."
        )

    if not df["source_record_id"].is_unique:
        raise ValueError(
            "Source record IDs are not unique."
        )

    print(f"Source records loaded: {original_records:,}")
    print("Source record ID integrity: PASS")

    # --------------------------------------------------
    # 2. Derive controlled temporal features
    # --------------------------------------------------

    parsed_dates = pd.to_datetime(
        df["incident_date"],
        errors="coerce",
    )

    missing_date_count = int(
        df["incident_date"].isna().sum()
    )

    invalid_date_count = int(
        (
            df["incident_date"].notna()
            & parsed_dates.isna()
        ).sum()
    )

    df["incident_date"] = parsed_dates.dt.strftime(
        "%Y-%m-%d"
    )

    df["incident_year"] = (
        parsed_dates.dt.year.astype("Int64")
    )

    df["incident_month"] = (
        parsed_dates.dt.month.astype("Int64")
    )

    df["incident_quarter"] = (
        parsed_dates.dt.quarter.astype("Int64")
    )

    # Monday = 0, Sunday = 6
    df["incident_day_of_week"] = (
        parsed_dates.dt.day_of_week.astype("Int64")
    )

    # --------------------------------------------------
    # 3. Build core analytical dataset
    # --------------------------------------------------

    analytical_fields = [
        "source_record_id",
        "source_row_number",
        "incident_id",
        "jurisdiction",
        "victim.industry.name",
        "victim.industry",
        "incident_date",
        "incident_year",
        "incident_month",
        "incident_quarter",
        "incident_day_of_week",
    ]

    analytical = df[analytical_fields].copy()

    # Preserve all source records.
    if len(analytical) != original_records:
        raise AssertionError(
            "Analytical dataset record count has changed."
        )

    if not analytical["source_record_id"].is_unique:
        raise AssertionError(
            "Analytical dataset contains duplicate source record IDs."
        )

    analytical.to_csv(
        ANALYTICAL_FILE,
        index=False,
    )

    # --------------------------------------------------
    # 4. Build separate narrative corpus
    # --------------------------------------------------

    narrative_mask = (
        df["summary"].notna()
        & df["summary"].astype(str).str.strip().ne("")
    )

    narrative = df.loc[
        narrative_mask,
        ["source_record_id", "summary"],
    ].copy()

    narrative["summary_length"] = (
        narrative["summary"].astype(str).str.len()
    )

    narrative.to_csv(
        NARRATIVE_FILE,
        index=False,
    )

    # Raw summaries remain unprocessed.
    # They are not approved default model inputs.

    # --------------------------------------------------
    # 5. Calculate preprocessing evidence
    # --------------------------------------------------

    duplicate_id_records = int(
        df["duplicate_incident_id"].sum()
    )

    missing_jurisdiction = int(
        df["jurisdiction"].isna().sum()
    )

    missing_industry = int(
        df["victim.industry.name"].isna().sum()
    )

    empty_narratives = int(
        original_records - len(narrative)
    )

    manifest = {
        "project": "IRON SHIELD",
        "artifact": "Feature Preprocessing Pipeline",
        "pipeline_version": "1.0.0",
        "preprocessing_timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "source_file": str(
            INPUT_FILE.relative_to(PROJECT_ROOT)
        ),
        "source_sha256": sha256_file(INPUT_FILE),
        "source_records": original_records,
        "analytical_dataset": {
            "file": str(
                ANALYTICAL_FILE.relative_to(PROJECT_ROOT)
            ),
            "records": len(analytical),
            "fields": analytical_fields,
            "unique_source_record_ids": int(
                analytical["source_record_id"].nunique()
            ),
        },
        "narrative_corpus": {
            "file": str(
                NARRATIVE_FILE.relative_to(PROJECT_ROOT)
            ),
            "records": len(narrative),
            "fields": [
                "source_record_id",
                "summary",
                "summary_length",
            ],
            "empty_or_missing_summaries": empty_narratives,
            "processing_status": "RAW_UNREVIEWED",
            "default_model_input_approved": False,
        },
        "data_quality": {
            "missing_incident_dates": missing_date_count,
            "invalid_incident_dates": invalid_date_count,
            "missing_jurisdiction": missing_jurisdiction,
            "missing_industry_category": missing_industry,
            "records_with_duplicated_incident_ids": (
                duplicate_id_records
            ),
            "records_removed": 0,
            "missing_values_imputed": 0,
        },
        "derived_temporal_features": {
            "incident_year": "Calendar year of valid incident date",
            "incident_month": "Calendar month, 1 to 12",
            "incident_quarter": "Calendar quarter, 1 to 4",
            "incident_day_of_week": (
                "Monday = 0 through Sunday = 6"
            ),
            "missing_dates": "Retained as missing; not imputed",
        },
        "candidate_model_fields": [
            "jurisdiction",
            "victim.industry.name",
            "incident_year",
            "incident_month",
            "incident_quarter",
            "incident_day_of_week",
        ],
        "conditional_alternative_features": {
            "victim.industry": (
                "Detailed industry code. Alternative to "
                "victim.industry.name for granular analysis. "
                "Requires classification hierarchy validation "
                "and explicit model-specific approval."
            ),
        },
        "feature_dependency_controls": [
            (
                "victim.industry.name and victim.industry represent "
                "related industry information."
            ),
            (
                "Do not include both representations by default. "
                "Document justification and evaluate redundancy "
                "before approving joint use."
            ),
            (
                "Preserve original detailed industry codes as text, "
                "including variable-length and non-standard values."
            ),
        ],
        "traceability_only_fields": [
            "source_record_id",
            "source_row_number",
            "incident_id",
        ],
        "excluded_from_default_model_inputs": [
            "incident_id",
            "source_record_id",
            "source_row_number",
            "incident_date",
            "summary",
            "incident_status",
            "security_incident.*",
            "duplicate_incident_id",
            "duplicate_incident_id_count",
            "has_incident_id",
            "has_reference",
            "has_summary",
            "reference",
            "source_id",
            "schema_name",
            "schema_version",
        ],
        "governance_controls": [
            "No automatic record deduplication",
            "No missing-value imputation",
            "Source identifiers retained for traceability only",
            "Incident status excluded from model inputs",
            "Narratives isolated pending privacy and leakage review",
            "Industry codes retained as strings",
            "Derived temporal features require valid incident dates",
            "Candidate model fields require application-specific approval",
        ],
    }

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------
    # 6. Report
    # --------------------------------------------------

    print("\nPREPROCESSING RESULTS")
    print("-" * 70)

    print(f"Source records: {original_records:,}")
    print(f"Analytical records: {len(analytical):,}")
    print(f"Narrative records: {len(narrative):,}")
    print(f"Missing incident dates: {missing_date_count:,}")
    print(f"Invalid incident dates: {invalid_date_count:,}")
    print(f"Missing jurisdiction: {missing_jurisdiction:,}")
    print(f"Missing industry category: {missing_industry:,}")
    print(f"Duplicated incident ID records retained: {duplicate_id_records:,}")
    print("Records removed: 0")
    print("Missing values imputed: 0")

    print("\nOUTPUT FILES")
    print("-" * 70)
    print(ANALYTICAL_FILE.relative_to(PROJECT_ROOT))
    print(NARRATIVE_FILE.relative_to(PROJECT_ROOT))
    print(MANIFEST_FILE.relative_to(PROJECT_ROOT))

    print("\nFEATURE PREPROCESSING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
