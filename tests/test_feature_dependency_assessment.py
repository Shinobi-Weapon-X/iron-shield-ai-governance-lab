import pandas as pd
import pytest

from governance import feature_dependency_assessment as assessment


def make_row(field, feature_class, predictive_use="CONDITIONAL"):
    return {
        "field_name": field,
        "feature_class": feature_class,
        "predictive_use": predictive_use,
        "target_use": "NO",
    }


def test_target_outcomes_are_restricted():
    result = assessment.assess(
        make_row("security_incident.Confirmed", "TARGET_OR_OUTCOME")
    )

    assert result["leakage_risk"] == "HIGH"
    assert (
        result["model_input_decision"]
        == "PROHIBITED_AS_DEFAULT_MODEL_INPUT"
    )


def test_traceability_identifiers_are_prohibited():
    result = assessment.assess(
        make_row("incident_id", "TRACEABILITY", "PROHIBITED")
    )

    assert result["model_input_decision"] == "PROHIBITED"
    assert result["dependency_group"] == (
        "Identifiers and source traceability"
    )


def test_source_metadata_is_prohibited():
    result = assessment.assess(
        make_row("schema_name", "SOURCE_METADATA", "PROHIBITED")
    )

    assert result["model_input_decision"] == "PROHIBITED"
    assert result["dependency_group"] == "Source and schema metadata"


def test_data_quality_is_not_a_default_model_input():
    result = assessment.assess(
        make_row("has_summary", "DATA_QUALITY", "PROHIBITED")
    )

    assert (
        result["model_input_decision"]
        == "PROHIBITED_AS_DEFAULT_MODEL_INPUT"
    )


def test_narrative_requires_leakage_review():
    result = assessment.assess(
        make_row("summary", "TEXT_ANALYTICS", "CANDIDATE")
    )

    assert result["leakage_risk"] == "HIGH"
    assert result["model_input_decision"] == "CONDITIONAL"
    assert "temporal cut-off" in result["approval_conditions"]


def test_industry_representations_are_not_approved_together_by_default():
    broad = assessment.assess(
        make_row("victim.industry.name", "ANALYTICAL_DIMENSION", "CANDIDATE")
    )

    detailed = assessment.assess(
        make_row("victim.industry", "ANALYTICAL_DIMENSION", "CONDITIONAL")
    )

    assert broad["dependency_group"] == detailed["dependency_group"]
    assert broad["model_input_decision"] == "CANDIDATE_REQUIRES_APPROVAL"
    assert detailed["model_input_decision"] == "CONDITIONAL"
    assert "Do not combine" in broad["approval_conditions"]


def test_temporal_features_require_prediction_time_controls():
    result = assessment.assess(
        make_row("incident_date", "TEMPORAL")
    )

    assert result["leakage_risk"] == "HIGH"
    assert result["model_input_decision"] == "CONDITIONAL"
    assert "prediction timestamp" in result["approval_conditions"]


def test_jurisdiction_representations_are_grouped():
    normalized = assessment.assess(
        make_row("jurisdiction", "ANALYTICAL_DIMENSION")
    )

    country_flag = assessment.assess(
        make_row("victim.country.SG", "ANALYTICAL_DIMENSION")
    )

    assert normalized["dependency_group"] == "Jurisdiction representation"
    assert country_flag["dependency_group"] == normalized["dependency_group"]
    assert "one geographic representation" in normalized["approval_conditions"]


def test_main_generates_complete_assessment(tmp_path, monkeypatch):
    source = pd.DataFrame([
        make_row("incident_id", "TRACEABILITY", "PROHIBITED"),
        make_row("security_incident.Confirmed", "TARGET_OR_OUTCOME"),
        make_row("schema_name", "SOURCE_METADATA", "PROHIBITED"),
        make_row("has_summary", "DATA_QUALITY", "PROHIBITED"),
        make_row("summary", "TEXT_ANALYTICS", "CANDIDATE"),
        make_row("victim.industry.name", "ANALYTICAL_DIMENSION", "CANDIDATE"),
        make_row("victim.industry", "ANALYTICAL_DIMENSION"),
        make_row("incident_date", "TEMPORAL"),
        make_row("jurisdiction", "ANALYTICAL_DIMENSION"),
    ])

    register_path = tmp_path / "feature_register.csv"
    output_path = tmp_path / "assessment.csv"

    source.to_csv(register_path, index=False)

    monkeypatch.setattr(assessment, "REGISTER", register_path)
    monkeypatch.setattr(assessment, "OUTPUT", output_path)

    assessment.main()

    generated = pd.read_csv(output_path)

    assert len(generated) == len(source)
    assert generated["field_name"].tolist() == source["field_name"].tolist()
    assert not generated.isna().any().any()
    assert generated["field_name"].is_unique


def test_main_rejects_missing_required_register_columns(
    tmp_path, monkeypatch
):
    register_path = tmp_path / "incomplete_register.csv"
    output_path = tmp_path / "assessment.csv"

    pd.DataFrame({
        "field_name": ["incident_id"],
        "feature_class": ["TRACEABILITY"],
    }).to_csv(register_path, index=False)

    monkeypatch.setattr(assessment, "REGISTER", register_path)
    monkeypatch.setattr(assessment, "OUTPUT", output_path)

    with pytest.raises(ValueError, match="Missing register columns"):
        assessment.main()
