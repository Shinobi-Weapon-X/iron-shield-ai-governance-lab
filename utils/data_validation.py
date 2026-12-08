from pathlib import Path
import hashlib
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data/processed/vcdb_normalized.csv"
MANIFEST_FILE = PROJECT_ROOT / "data/processed/vcdb_ingestion_manifest.json"
RAW_FILE = PROJECT_ROOT / "data/raw/vcdb/vcdb.csv"

ALLOWED_JURISDICTIONS = {
    "Singapore",
    "United Kingdom",
    "Australia",
    "United States",
    "European Union",
    "Unassigned",
}

ALLOWED_STATUSES = {
    "Confirmed",
    "Suspected",
    "Near miss",
    "False positive",
}

SOURCE_FIELDS = [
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
    "security_incident.Confirmed",
    "security_incident.Suspected",
    "security_incident.Near miss",
    "security_incident.False positive",
]


def calculate_sha256(file_path):
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def add_check(checks, category, name, status, observed, detail):
    checks.append({
        "category": category,
        "check": name,
        "status": status,
        "observed": observed,
        "detail": detail,
    })


def validate_vcdb(
    data_file=DATA_FILE,
    manifest_file=MANIFEST_FILE,
    raw_file=RAW_FILE,
):
    data_file = Path(data_file)
    manifest_file = Path(manifest_file)
    raw_file = Path(raw_file)

    if not data_file.exists():
        raise FileNotFoundError(
            f"Processed VCDB file not found: {data_file}"
        )

    if not manifest_file.exists():
        raise FileNotFoundError(
            f"Ingestion manifest not found: {manifest_file}"
        )

    df = pd.read_csv(data_file, low_memory=False)

    with open(manifest_file, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    required_columns = [
        "source_record_id",
        "source_row_number",
        "incident_id",
        "duplicate_incident_id",
        "duplicate_incident_id_count",
        "jurisdiction",
        "incident_status",
        "incident_date",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required validation columns are missing: "
            + ", ".join(missing_columns)
        )

    checks = []
    total_records = len(df)

    # --------------------------------------------------
    # 1. RECORD INTEGRITY
    # --------------------------------------------------

    unique_source_ids = int(
        df["source_record_id"].nunique(dropna=True)
    )

    missing_source_ids = int(
        df["source_record_id"].isna().sum()
    )

    source_ids_valid = (
        unique_source_ids == total_records
        and missing_source_ids == 0
    )

    add_check(
        checks,
        "Record Integrity",
        "Unique source record IDs",
        "PASS" if source_ids_valid else "FAIL",
        unique_source_ids,
        "Every source record must have a unique, non-missing internal ID.",
    )

    row_numbers = pd.to_numeric(
        df["source_row_number"],
        errors="coerce"
    )

    valid_row_numbers = (
        row_numbers.notna().all()
        and row_numbers.is_unique
        and row_numbers.tolist()
        == list(range(2, total_records + 2))
    )

    add_check(
        checks,
        "Record Integrity",
        "Source row-number integrity",
        "PASS" if valid_row_numbers else "FAIL",
        int(row_numbers.nunique()),
        "Row numbers must be unique and preserve the original CSV row positions.",
    )

    # --------------------------------------------------
    # 2. INCIDENT IDENTIFIER INTEGRITY
    # --------------------------------------------------

    missing_incident_ids = int(
        df["incident_id"].isna().sum()
    )

    duplicate_records = int(
        df["duplicate_incident_id"].fillna(False).astype(bool).sum()
    )

    duplicated_groups = int(
        df.loc[
            df["duplicate_incident_id"].fillna(False).astype(bool),
            "incident_id"
        ].nunique()
    )

    duplicate_count = (
        df["incident_id"]
        .map(df["incident_id"].value_counts(dropna=True))
        .fillna(0)
        .astype(int)
    )

    duplicate_flags_consistent = (
        (
            df["duplicate_incident_id"].fillna(False).astype(bool)
            == (duplicate_count > 1)
        ).all()
        and (
            pd.to_numeric(
                df["duplicate_incident_id_count"],
                errors="coerce"
            ).fillna(-1).astype(int)
            == duplicate_count
        ).all()
    )

    add_check(
        checks,
        "Identifier Integrity",
        "Missing original incident IDs",
        "WARNING" if missing_incident_ids else "PASS",
        missing_incident_ids,
        "Missing source identifiers are retained and should be investigated.",
    )

    add_check(
        checks,
        "Identifier Integrity",
        "Duplicated original incident IDs",
        "WARNING" if duplicate_records else "PASS",
        duplicate_records,
        f"{duplicated_groups} duplicated identifier groups. No automatic deduplication is performed.",
    )

    add_check(
        checks,
        "Identifier Integrity",
        "Duplicate indicator consistency",
        "PASS" if duplicate_flags_consistent else "FAIL",
        bool(duplicate_flags_consistent),
        "Duplicate flags and occurrence counts must agree with the original incident IDs.",
    )

    # --------------------------------------------------
    # 3. DATE INTEGRITY
    # --------------------------------------------------

    parsed_dates = pd.to_datetime(
        df["incident_date"],
        errors="coerce"
    )

    missing_dates = int(parsed_dates.isna().sum())
    valid_dates = int(parsed_dates.notna().sum())

    add_check(
        checks,
        "Date Integrity",
        "Incident date availability",
        "WARNING" if missing_dates else "PASS",
        missing_dates,
        f"{valid_dates} valid dates and {missing_dates} missing or invalid dates. Missing dates are not imputed.",
    )

    # --------------------------------------------------
    # 4. JURISDICTION INTEGRITY
    # --------------------------------------------------

    jurisdiction_values = set(
        df["jurisdiction"].dropna().unique()
    )

    unknown_jurisdictions = sorted(
        jurisdiction_values - ALLOWED_JURISDICTIONS
    )

    missing_jurisdictions = int(
        df["jurisdiction"].isna().sum()
    )

    unassigned_records = int(
        df["jurisdiction"].eq("Unassigned").sum()
    )

    jurisdiction_valid = (
        not unknown_jurisdictions
        and missing_jurisdictions == 0
    )

    add_check(
        checks,
        "Jurisdiction Integrity",
        "Recognised jurisdiction values",
        "PASS" if jurisdiction_valid else "FAIL",
        unknown_jurisdictions,
        "Jurisdiction values must match the configured classifications.",
    )

    add_check(
        checks,
        "Jurisdiction Integrity",
        "Unassigned jurisdiction records",
        "WARNING" if unassigned_records else "PASS",
        unassigned_records,
        "Unassigned records are retained; they must not automatically be treated as outside the target jurisdictions.",
    )

    # --------------------------------------------------
    # 5. INCIDENT STATUS INTEGRITY
    # --------------------------------------------------

    status_values = set(
        df["incident_status"].dropna().unique()
    )

    unknown_statuses = sorted(
        status_values - ALLOWED_STATUSES
    )

    missing_statuses = int(
        df["incident_status"].isna().sum()
    )

    status_valid = (
        not unknown_statuses
        and missing_statuses == 0
    )

    add_check(
        checks,
        "Incident Status Integrity",
        "Recognised incident statuses",
        "PASS" if status_valid else "FAIL",
        sorted(status_values),
        "Incident statuses must use the configured source classifications.",
    )

    # --------------------------------------------------
    # 6. SOURCE RECORD DUPLICATION
    # --------------------------------------------------

    available_source_fields = [
        field for field in SOURCE_FIELDS
        if field in df.columns
    ]

    exact_source_duplicates = int(
        df.duplicated(
            subset=available_source_fields,
            keep="first"
        ).sum()
    )

    add_check(
        checks,
        "Source Record Integrity",
        "Exact duplicate selected-field records",
        "WARNING" if exact_source_duplicates else "PASS",
        exact_source_duplicates,
        "Comparison covers the available selected original source fields, excluding generated traceability fields. It does not compare every field in the raw VCDB dataset.",
    )

    # --------------------------------------------------
    # 7. MANIFEST AND PROVENANCE INTEGRITY
    # --------------------------------------------------

    manifest_records_match = (
        manifest.get("total_records") == total_records
    )

    add_check(
        checks,
        "Provenance Integrity",
        "Manifest record count",
        "PASS" if manifest_records_match else "FAIL",
        manifest.get("total_records"),
        "Manifest record count must match the processed dataset.",
    )

    manifest_ids_match = (
        manifest.get("unique_source_record_ids")
        == unique_source_ids
    )

    add_check(
        checks,
        "Provenance Integrity",
        "Manifest unique source IDs",
        "PASS" if manifest_ids_match else "FAIL",
        manifest.get("unique_source_record_ids"),
        "Manifest unique source ID count must match the processed dataset.",
    )

    source_fingerprint = manifest.get("source_sha256", "")
    snapshot_id = manifest.get("source_snapshot_id", "")

    snapshot_id_valid = (
        bool(source_fingerprint)
        and snapshot_id == source_fingerprint[:12]
    )

    add_check(
        checks,
        "Provenance Integrity",
        "Snapshot fingerprint consistency",
        "PASS" if snapshot_id_valid else "FAIL",
        snapshot_id,
        "Snapshot ID must match the first 12 characters of the source SHA-256 fingerprint.",
    )

    if raw_file.exists():
        actual_raw_hash = calculate_sha256(raw_file)

        raw_fingerprint_valid = (
            actual_raw_hash == source_fingerprint
        )

        add_check(
            checks,
            "Provenance Integrity",
            "Raw source fingerprint",
            "PASS" if raw_fingerprint_valid else "FAIL",
            actual_raw_hash[:12],
            "Current raw source file must match the fingerprint recorded during ingestion.",
        )
    else:
        add_check(
            checks,
            "Provenance Integrity",
            "Raw source fingerprint",
            "INFO",
            "Raw source file unavailable",
            "Raw source file was not available for independent fingerprint verification.",
        )

    # --------------------------------------------------
    # 8. SUMMARY
    # --------------------------------------------------

    passed = sum(
        check["status"] == "PASS" for check in checks
    )

    warnings = sum(
        check["status"] == "WARNING" for check in checks
    )

    failed = sum(
        check["status"] == "FAIL" for check in checks
    )

    informational = sum(
        check["status"] == "INFO" for check in checks
    )

    overall_status = (
        "FAIL" if failed
        else "PASS WITH WARNINGS" if warnings
        else "PASS"
    )

    report = {
        "project": "IRON SHIELD",
        "dataset": "VERIS Community Database",
        "overall_status": overall_status,
        "total_records": total_records,
        "checks": checks,
        "summary": {
            "total_checks": len(checks),
            "passed": passed,
            "warnings": warnings,
            "failed": failed,
            "informational": informational,
        },
    }

    return report


def print_report(report):

    print("\nIRON SHIELD | DATA QUALITY VALIDATION")
    print("=" * 65)

    print("Dataset records:", f"{report['total_records']:,}")
    print("Overall status:", report["overall_status"])

    print("\nVALIDATION RESULTS")
    print("-" * 65)

    for check in report["checks"]:
        print(
            f"[{check['status']:<7}] "
            f"{check['category']} | "
            f"{check['check']}"
        )
        print("         Observed:", check["observed"])
        print("         Detail:", check["detail"])

    summary = report["summary"]

    print("\nVALIDATION SUMMARY")
    print("-" * 65)
    print("Total checks:", summary["total_checks"])
    print("Passed:", summary["passed"])
    print("Warnings:", summary["warnings"])
    print("Failed:", summary["failed"])
    print("Informational:", summary["informational"])

    print("\nDATA QUALITY VALIDATION COMPLETED")


if __name__ == "__main__":
    result = validate_vcdb()
    print_report(result)
