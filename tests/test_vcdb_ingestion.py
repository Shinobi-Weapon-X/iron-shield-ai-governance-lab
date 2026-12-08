import json

import pandas as pd
import pytest

from ingestion import vcdb_ingestion as ingestion


@pytest.fixture
def synthetic_vcdb(tmp_path, monkeypatch):
    raw_file = tmp_path / "vcdb.csv"
    output_dir = tmp_path / "processed"

    source = pd.DataFrame({
        "incident_id": ["INC-001", "INC-002", "INC-003"],
        "reference": ["REF-001", "REF-002", "REF-003"],
        "summary": ["Incident one", "Incident two", "Incident three"],
        "timeline.incident.year": [2024, 2023, 2022],
        "timeline.incident.month": [1, 2, 3],
        "timeline.incident.day": [10, 11, 12],
        "victim.industry": ["Finance", "Healthcare", "Retail"],
        "victim.industry.name": ["Finance", "Healthcare", "Retail"],
        "security_incident.Confirmed": [True, True, False],
        "security_incident.Suspected": [False, False, True],
        "security_incident.Near miss": [False, False, False],
        "security_incident.False positive": [False, False, False],
        "victim.country.US": [True, False, False],
        "victim.country.NO": [True, False, False],
        "victim.country.Unknown": [False, True, False],
        "victim.country.SG": [False, False, True],
    })

    source.to_csv(raw_file, index=False)

    monkeypatch.setattr(ingestion, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ingestion, "RAW_FILE", raw_file)
    monkeypatch.setattr(ingestion, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        ingestion, "OUTPUT_FILE", output_dir / "vcdb_normalized.csv"
    )
    monkeypatch.setattr(
        ingestion, "MANIFEST_FILE",
        output_dir / "vcdb_ingestion_manifest.json"
    )

    return source, output_dir


def test_all_source_country_indicators_are_retained(synthetic_vcdb):
    source, output_dir = synthetic_vcdb

    normalized = ingestion.ingest_vcdb()

    source_country_fields = [
        column for column in source.columns
        if column.startswith("victim.country.")
    ]

    for field in source_country_fields:
        assert field in normalized.columns

    saved = pd.read_csv(
        output_dir / "vcdb_normalized.csv",
        low_memory=False
    )

    for field in source_country_fields:
        assert field in saved.columns


def test_existing_jurisdiction_mapping_remains_compatible(synthetic_vcdb):
    _, _ = synthetic_vcdb

    normalized = ingestion.ingest_vcdb()

    assert normalized["jurisdiction"].tolist() == [
        "United States",
        "Unassigned",
        "Singapore",
    ]


def test_multiple_country_indicators_are_preserved(synthetic_vcdb):
    _, _ = synthetic_vcdb

    normalized = ingestion.ingest_vcdb()

    assert normalized.loc[0, "victim.country.US"] == True
    assert normalized.loc[0, "victim.country.NO"] == True

    active_country_flags = [
        field for field in normalized.columns
        if field.startswith("victim.country.")
        and normalized.loc[0, field] == True
    ]

    assert set(active_country_flags) == {
        "victim.country.US",
        "victim.country.NO",
    }


def test_unknown_country_indicator_is_preserved(synthetic_vcdb):
    _, _ = synthetic_vcdb

    normalized = ingestion.ingest_vcdb()

    assert normalized.loc[1, "victim.country.Unknown"] == True
    assert normalized.loc[1, "jurisdiction"] == "Unassigned"


def test_ingestion_preserves_all_source_records(synthetic_vcdb):
    source, _ = synthetic_vcdb

    normalized = ingestion.ingest_vcdb()

    assert len(normalized) == len(source)
    assert normalized["source_record_id"].is_unique


def test_manifest_records_geographic_source_provenance(synthetic_vcdb):
    source, output_dir = synthetic_vcdb

    ingestion.ingest_vcdb()

    manifest_path = output_dir / "vcdb_ingestion_manifest.json"

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    geography = manifest["geographic_source_fields"]

    expected_country_fields = [
        column for column in source.columns
        if column.startswith("victim.country.")
    ]

    expected_non_country_count = (
        len(source.columns) - len(expected_country_fields)
    )

    assert geography["source_country_indicators_discovered"] == 4
    assert geography["source_country_indicators_retained"] == 4
    assert set(
        geography["retained_country_indicator_names"]
    ) == set(expected_country_fields)

    assert geography["non_country_fields_retained"] == (
        expected_non_country_count
    )

    assert geography["retention_purpose"] == (
        "Source-level geographic evidence and traceability"
    )

    assert geography["model_feature_approval"] == (
        "NOT_GRANTED_BY_INGESTION"
    )
