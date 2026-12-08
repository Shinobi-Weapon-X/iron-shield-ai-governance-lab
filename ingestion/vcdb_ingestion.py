from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "data/raw/vcdb/vcdb.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_FILE = OUTPUT_DIR / "vcdb_normalized.csv"
MANIFEST_FILE = OUTPUT_DIR / "vcdb_ingestion_manifest.json"


EU_COUNTRY_CODES = [
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE",
    "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV",
    "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE"
]

JURISDICTION_GROUPS = {
    "Singapore": ["SG"],
    "United Kingdom": ["GB"],
    "Australia": ["AU"],
    "United States": ["US"],
    "European Union": EU_COUNTRY_CODES,
}

COUNTRY_CODES = [
    code
    for codes in JURISDICTION_GROUPS.values()
    for code in codes
]


BASE_FIELDS = [
    "incident_id",
    "reference",
    "summary",
    "schema_name",
    "schema_version",
    "source_id",
    "timeline.incident.year",
    "timeline.incident.month",
    "timeline.incident.day",
    "victim.industry",
    "victim.industry.name",
]

STATUS_FIELDS = [
    "security_incident.Confirmed",
    "security_incident.Suspected",
    "security_incident.Near miss",
    "security_incident.False positive",
]

COUNTRY_FIELDS = [
    f"victim.country.{code}" for code in COUNTRY_CODES
]

SOURCE_FIELDS = BASE_FIELDS + STATUS_FIELDS + COUNTRY_FIELDS


def calculate_sha256(file_path):
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def ingest_vcdb():

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"VCDB source file not found: {RAW_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nIRON SHIELD | VCDB INGESTION")
    print("=" * 50)

    # Identify the exact source snapshot
    source_sha256 = calculate_sha256(RAW_FILE)
    snapshot_id = source_sha256[:12]

    # Discover all source country indicators from the CSV header.
    source_columns = pd.read_csv(
        RAW_FILE,
        nrows=0
    ).columns.tolist()

    source_country_fields = [
        column
        for column in source_columns
        if column.startswith("victim.country.")
    ]

    selected_fields = set(SOURCE_FIELDS) | set(source_country_fields)

    df = pd.read_csv(
        RAW_FILE,
        usecols=lambda column: column in selected_fields,
        low_memory=False
    )

    print(f"Records loaded: {len(df):,}")
    print(f"Fields loaded: {len(df.columns)}")

    missing_fields = [
        field for field in SOURCE_FIELDS
        if field not in df.columns
    ]

    print(f"Missing selected fields: {len(missing_fields)}")

    normalized = df.copy()

    # Source record traceability
    # Row number 1 is the CSV header.
    normalized["source_row_number"] = (
        normalized.index + 2
    )

    normalized["source_record_id"] = [
        f"VCDB-{snapshot_id}-{row_number:06d}"
        for row_number in range(1, len(normalized) + 1)
    ]

    # Preserve the original VCDB identifier.
    # Flag repeated identifiers without removing any records.
    if "incident_id" in normalized.columns:

        incident_id_counts = (
            normalized["incident_id"]
            .value_counts(dropna=True)
        )

        normalized["duplicate_incident_id_count"] = (
            normalized["incident_id"]
            .map(incident_id_counts)
            .fillna(0)
            .astype(int)
        )

        normalized["duplicate_incident_id"] = (
            normalized["duplicate_incident_id_count"] > 1
        )

    else:
        normalized["duplicate_incident_id_count"] = 0
        normalized["duplicate_incident_id"] = False

    # Geographic normalization
    normalized["jurisdiction"] = pd.NA

    for jurisdiction, codes in JURISDICTION_GROUPS.items():

        fields = [
            f"victim.country.{code}"
            for code in codes
            if f"victim.country.{code}" in normalized.columns
        ]

        if fields:
            mask = normalized[fields].eq(True).any(axis=1)
            normalized.loc[mask, "jurisdiction"] = jurisdiction

    normalized["jurisdiction"] = (
        normalized["jurisdiction"].fillna("Unassigned")
    )

    # Incident status normalization
    status_mapping = {
        "security_incident.Confirmed": "Confirmed",
        "security_incident.Suspected": "Suspected",
        "security_incident.Near miss": "Near miss",
        "security_incident.False positive": "False positive",
    }

    normalized["incident_status"] = pd.NA

    for field, label in status_mapping.items():

        if field in normalized.columns:
            mask = normalized[field].eq(True)

            normalized.loc[
                mask & normalized["incident_status"].isna(),
                "incident_status"
            ] = label

    # Date normalization
    date_fields = [
        "timeline.incident.year",
        "timeline.incident.month",
        "timeline.incident.day",
    ]

    for field in date_fields:
        if field in normalized.columns:
            normalized[field] = pd.to_numeric(
                normalized[field],
                errors="coerce"
            )

    date_components = {
        "year": normalized.get(
            "timeline.incident.year",
            pd.Series(pd.NA, index=normalized.index)
        ),
        "month": normalized.get(
            "timeline.incident.month",
            pd.Series(pd.NA, index=normalized.index)
        ),
        "day": normalized.get(
            "timeline.incident.day",
            pd.Series(pd.NA, index=normalized.index)
        ),
    }

    normalized["incident_date"] = pd.to_datetime(
        date_components,
        errors="coerce"
    )

    # Metadata availability indicators
    for field, indicator in [
        ("incident_id", "has_incident_id"),
        ("reference", "has_reference"),
        ("summary", "has_summary"),
    ]:
        normalized[indicator] = (
            normalized[field].notna()
            if field in normalized.columns
            else False
        )

    # Verify internal record identifier uniqueness
    if not normalized["source_record_id"].is_unique:
        raise ValueError(
            "Source record ID uniqueness validation failed."
        )

    # Export curated data
    normalized.to_csv(OUTPUT_FILE, index=False)

    jurisdiction_counts = (
        normalized["jurisdiction"].value_counts(dropna=False)
    )

    status_counts = (
        normalized["incident_status"].value_counts(dropna=False)
    )

    duplicate_id_records = int(
        normalized["duplicate_incident_id"].sum()
    )

    duplicate_id_groups = int(
        (
            normalized.loc[
                normalized["duplicate_incident_id"],
                "incident_id"
            ].nunique()
        )
    )

    retained_country_fields = [
        field for field in source_country_fields
        if field in df.columns
    ]

    non_country_fields = [
        field for field in df.columns
        if not field.startswith("victim.country.")
    ]

    manifest = {
        "project": "IRON SHIELD",
        "source": "VERIS Community Database",
        "source_file": str(RAW_FILE.relative_to(PROJECT_ROOT)),
        "source_sha256": source_sha256,
        "source_snapshot_id": snapshot_id,
        "source_record_id_method": (
            "SHA-256 snapshot prefix plus original CSV data-row position"
        ),
        "ingestion_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_records": int(len(normalized)),
        "unique_source_record_ids": int(
            normalized["source_record_id"].nunique()
        ),
        "duplicate_incident_id_records": duplicate_id_records,
        "unique_duplicated_incident_ids": duplicate_id_groups,
        "selected_fields_available": int(len(df.columns)),
        "missing_source_fields": missing_fields,
        "geographic_source_fields": {
            "source_country_indicators_discovered": int(
                len(source_country_fields)
            ),
            "source_country_indicators_retained": int(
                len(retained_country_fields)
            ),
            "retained_country_indicator_names": (
                retained_country_fields
            ),
            "non_country_fields_retained": int(
                len(non_country_fields)
            ),
            "retention_purpose": (
                "Source-level geographic evidence and traceability"
            ),
            "model_feature_approval": (
                "NOT_GRANTED_BY_INGESTION"
            ),
        },
        "jurisdiction_distribution": {
            str(k): int(v)
            for k, v in jurisdiction_counts.items()
        },
        "incident_status_distribution": {
            str(k): int(v)
            for k, v in status_counts.items()
        },
        "output_file": str(
            OUTPUT_FILE.relative_to(PROJECT_ROOT)
        ),
    }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, default=str)

    print("\nSOURCE TRACEABILITY")
    print("Snapshot ID:", snapshot_id)
    print(
        "Unique source record IDs:",
        normalized["source_record_id"].nunique()
    )
    print(
        "Records with duplicated incident IDs:",
        f"{duplicate_id_records:,}"
    )
    print(
        "Unique duplicated incident IDs:",
        f"{duplicate_id_groups:,}"
    )

    print("\nJURISDICTION DISTRIBUTION")
    for name, count in jurisdiction_counts.items():
        print(f"{name}: {count:,}")

    print("\nINCIDENT STATUS DISTRIBUTION")
    for name, count in status_counts.items():
        print(f"{name}: {count:,}")

    print("\nOUTPUT FILES")
    print(OUTPUT_FILE)
    print(MANIFEST_FILE)

    print("\nVCDB INGESTION COMPLETED")

    return normalized


if __name__ == "__main__":
    ingest_vcdb()
