import json

import pandas as pd
import pytest

from intelligence import feature_preprocessing as preprocessing


@pytest.fixture
def preprocessing_run(tmp_path, monkeypatch):

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"

    input_dir.mkdir()
    output_dir.mkdir()

    input_file = input_dir / "vcdb_normalized.csv"

    source = pd.DataFrame({
        "source_record_id": [
            "VCDB-test-000001",
            "VCDB-test-000002",
            "VCDB-test-000003",
            "VCDB-test-000004",
        ],
        "source_row_number": [2, 3, 4, 5],
        "incident_id": [
            "INC-001",
            "INC-001",
            "INC-003",
            "INC-004",
        ],
        "jurisdiction": [
            "Singapore",
            "United Kingdom",
            "Australia",
            "United States",
        ],
        "victim.industry.name": [
            "Finance",
            "Healthcare",
            "Retail",
            "Public",
        ],
        "victim.industry": [
            "522110",
            "621111",
            "447110",
            "923140",
        ],
        "incident_date": [
            "2024-01-10",
            "2024-04-01",
            None,
            "not-a-date",
        ],
        "summary": [
            "Incident A",
            " ",
            None,
            "Incident D",
        ],
        "duplicate_incident_id": [
            True,
            True,
            False,
            False,
        ],
    })

    source.to_csv(input_file, index=False)

    analytical_file = output_dir / "analytical.csv"
    narrative_file = output_dir / "narrative.csv"
    manifest_file = output_dir / "manifest.json"

    monkeypatch.setattr(
        preprocessing,
        "PROJECT_ROOT",
        tmp_path,
    )
    monkeypatch.setattr(
        preprocessing,
        "INPUT_FILE",
        input_file,
    )
    monkeypatch.setattr(
        preprocessing,
        "OUTPUT_DIR",
        output_dir,
    )
    monkeypatch.setattr(
        preprocessing,
        "ANALYTICAL_FILE",
        analytical_file,
    )
    monkeypatch.setattr(
        preprocessing,
        "NARRATIVE_FILE",
        narrative_file,
    )
    monkeypatch.setattr(
        preprocessing,
        "MANIFEST_FILE",
        manifest_file,
    )

    preprocessing.main()

    return {
        "source": source,
        "analytical": pd.read_csv(analytical_file),
        "narrative": pd.read_csv(narrative_file),
        "manifest": json.loads(
            manifest_file.read_text(encoding="utf-8")
        ),
        "input_file": input_file,
    }


def test_all_source_records_are_preserved(preprocessing_run):

    source = preprocessing_run["source"]
    analytical = preprocessing_run["analytical"]

    assert len(analytical) == len(source)
    assert analytical["source_record_id"].is_unique

    assert set(analytical["source_record_id"]) == set(
        source["source_record_id"]
    )


def test_temporal_features_are_derived_correctly(preprocessing_run):

    analytical = preprocessing_run["analytical"]

    first = analytical.iloc[0]

    assert first["incident_year"] == 2024
    assert first["incident_month"] == 1
    assert first["incident_quarter"] == 1
    assert first["incident_day_of_week"] == 2

    second = analytical.iloc[1]

    assert second["incident_year"] == 2024
    assert second["incident_month"] == 4
    assert second["incident_quarter"] == 2
    assert second["incident_day_of_week"] == 0

    missing_date_rows = analytical[
        analytical["source_record_id"].isin([
            "VCDB-test-000003",
            "VCDB-test-000004",
        ])
    ]

    temporal_fields = [
        "incident_year",
        "incident_month",
        "incident_quarter",
        "incident_day_of_week",
    ]

    assert missing_date_rows[temporal_fields].isna().all().all()


def test_narrative_corpus_excludes_empty_summaries(preprocessing_run):

    narrative = preprocessing_run["narrative"]

    assert len(narrative) == 2

    assert set(narrative["source_record_id"]) == {
        "VCDB-test-000001",
        "VCDB-test-000004",
    }

    assert narrative["summary"].notna().all()

    assert narrative["summary"].astype(str).str.strip().ne("").all()

    assert (narrative["summary_length"] > 0).all()


def test_analytical_and_narrative_datasets_are_separated(
    preprocessing_run
):

    analytical = preprocessing_run["analytical"]
    narrative = preprocessing_run["narrative"]

    assert "summary" not in analytical.columns
    assert "incident_status" not in analytical.columns

    assert "incident_status" not in narrative.columns

    assert "source_record_id" in analytical.columns
    assert "source_record_id" in narrative.columns


def test_manifest_records_governance_controls(preprocessing_run):

    manifest = preprocessing_run["manifest"]

    assert manifest["source_records"] == 4

    assert manifest["analytical_dataset"]["records"] == 4
    assert manifest["narrative_corpus"]["records"] == 2

    assert manifest["data_quality"]["missing_incident_dates"] == 1
    assert manifest["data_quality"]["invalid_incident_dates"] == 1

    assert manifest["data_quality"]["records_removed"] == 0
    assert manifest["data_quality"]["missing_values_imputed"] == 0

    assert (
        manifest["narrative_corpus"]["default_model_input_approved"]
        is False
    )

    assert "incident_status" in (
        manifest["excluded_from_default_model_inputs"]
    )

    assert "incident_id" in manifest["traceability_only_fields"]

    assert (
        "Incident status excluded from model inputs"
        in manifest["governance_controls"]
    )


def test_missing_required_source_field_is_rejected(
    tmp_path,
    monkeypatch,
):

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"

    input_dir.mkdir()
    output_dir.mkdir()

    input_file = input_dir / "vcdb_normalized.csv"

    incomplete_source = pd.DataFrame({
        "source_record_id": ["VCDB-test-000001"],
        "source_row_number": [2],
    })

    incomplete_source.to_csv(input_file, index=False)

    monkeypatch.setattr(preprocessing, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(preprocessing, "INPUT_FILE", input_file)
    monkeypatch.setattr(preprocessing, "OUTPUT_DIR", output_dir)

    with pytest.raises(ValueError, match="Missing required source fields"):
        preprocessing.main()


def test_industry_code_is_conditional_alternative(preprocessing_run):

    manifest = preprocessing_run["manifest"]

    candidates = manifest["candidate_model_fields"]
    alternatives = manifest["conditional_alternative_features"]

    assert "victim.industry.name" in candidates
    assert "victim.industry" not in candidates

    assert "victim.industry" in alternatives

    assert "classification hierarchy validation" in (
        alternatives["victim.industry"]
    )


def test_industry_feature_dependency_is_documented(preprocessing_run):

    manifest = preprocessing_run["manifest"]

    controls = " ".join(
        manifest["feature_dependency_controls"]
    ).lower()

    assert "related industry information" in controls
    assert "do not include both representations by default" in controls
    assert "evaluate redundancy" in controls
