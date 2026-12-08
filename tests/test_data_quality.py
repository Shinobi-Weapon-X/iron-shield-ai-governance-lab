import json

import pandas as pd
import pytest

from utils.data_validation import validate_vcdb


@pytest.fixture
def validation_files(tmp_path):

    data_file = tmp_path / "vcdb_normalized.csv"
    manifest_file = tmp_path / "vcdb_ingestion_manifest.json"
    raw_file = tmp_path / "vcdb.csv"

    df = pd.DataFrame({
        "source_record_id": [
            "VCDB-test-000001",
            "VCDB-test-000002",
            "VCDB-test-000003",
        ],
        "source_row_number": [2, 3, 4],
        "incident_id": ["INC-001", "INC-002", "INC-003"],
        "duplicate_incident_id": [False, False, False],
        "duplicate_incident_id_count": [1, 1, 1],
        "jurisdiction": [
            "Singapore",
            "United Kingdom",
            "Australia",
        ],
        "incident_status": [
            "Confirmed",
            "Suspected",
            "Near miss",
        ],
        "incident_date": [
            "2024-01-10",
            "2024-02-15",
            "2024-03-20",
        ],
        "reference": ["ref-1", "ref-2", "ref-3"],
        "summary": ["Incident A", "Incident B", "Incident C"],
        "schema_name": ["VERIS"] * 3,
        "schema_version": ["1.4"] * 3,
        "source_id": ["source-1", "source-2", "source-3"],
        "timeline.incident.year": [2024, 2024, 2024],
        "timeline.incident.month": [1, 2, 3],
        "timeline.incident.day": [10, 15, 20],
        "victim.industry": ["Finance", "Healthcare", "Retail"],
        "victim.industry.name": [
            "Finance",
            "Healthcare",
            "Retail",
        ],
    })

    df.to_csv(data_file, index=False)

    raw_file.write_text(
        "synthetic VCDB test snapshot",
        encoding="utf-8"
    )

    import hashlib

    digest = hashlib.sha256(
        raw_file.read_bytes()
    ).hexdigest()

    manifest = {
        "total_records": 3,
        "unique_source_record_ids": 3,
        "source_sha256": digest,
        "source_snapshot_id": digest[:12],
    }

    manifest_file.write_text(
        json.dumps(manifest),
        encoding="utf-8"
    )

    return data_file, manifest_file, raw_file


def get_check(report, check_name):
    return next(
        check
        for check in report["checks"]
        if check["check"] == check_name
    )


def test_valid_dataset_passes(validation_files):

    data, manifest, raw = validation_files

    report = validate_vcdb(data, manifest, raw)

    assert report["overall_status"] == "PASS"
    assert report["summary"]["failed"] == 0
    assert report["summary"]["warnings"] == 0


def test_duplicate_incident_ids_generate_warning(validation_files):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)

    df.loc[1, "incident_id"] = "INC-001"

    df["duplicate_incident_id"] = (
        df["incident_id"].duplicated(keep=False)
    )

    df["duplicate_incident_id_count"] = (
        df["incident_id"]
        .map(df["incident_id"].value_counts())
    )

    df.to_csv(data, index=False)

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Duplicated original incident IDs"
    )

    assert check["status"] == "WARNING"
    assert check["observed"] == 2


def test_missing_dates_generate_warning(validation_files):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)
    df.loc[0, "incident_date"] = None
    df.to_csv(data, index=False)

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Incident date availability"
    )

    assert check["status"] == "WARNING"
    assert check["observed"] == 1


def test_unassigned_jurisdictions_generate_warning(validation_files):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)
    df.loc[0, "jurisdiction"] = "Unassigned"
    df.to_csv(data, index=False)

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Unassigned jurisdiction records"
    )

    assert check["status"] == "WARNING"
    assert check["observed"] == 1


def test_invalid_jurisdiction_generates_failure(validation_files):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)
    df.loc[0, "jurisdiction"] = "Unknown Region"
    df.to_csv(data, index=False)

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Recognised jurisdiction values"
    )

    assert check["status"] == "FAIL"
    assert report["overall_status"] == "FAIL"


def test_duplicate_indicator_inconsistency_generates_failure(
    validation_files
):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)

    df.loc[0, "duplicate_incident_id"] = True
    df.loc[0, "duplicate_incident_id_count"] = 2

    df.to_csv(data, index=False)

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Duplicate indicator consistency"
    )

    assert check["status"] == "FAIL"
    assert report["overall_status"] == "FAIL"


def test_manifest_record_mismatch_generates_failure(validation_files):

    data, manifest, raw = validation_files

    metadata = json.loads(manifest.read_text())
    metadata["total_records"] = 999

    manifest.write_text(json.dumps(metadata))

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Manifest record count"
    )

    assert check["status"] == "FAIL"


def test_source_fingerprint_mismatch_generates_failure(validation_files):

    data, manifest, raw = validation_files

    metadata = json.loads(manifest.read_text())
    metadata["source_sha256"] = "0" * 64
    metadata["source_snapshot_id"] = "0" * 12

    manifest.write_text(json.dumps(metadata))

    report = validate_vcdb(data, manifest, raw)

    check = get_check(
        report,
        "Raw source fingerprint"
    )

    assert check["status"] == "FAIL"


def test_missing_required_column_is_rejected(validation_files):

    data, manifest, raw = validation_files

    df = pd.read_csv(data)
    df = df.drop(columns=["source_record_id"])
    df.to_csv(data, index=False)

    with pytest.raises(ValueError):
        validate_vcdb(data, manifest, raw)
