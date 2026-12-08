from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    PROJECT_ROOT
    / "governance"
    / "iron_shield_feature_engineering_spec.csv"
)


SPECIFICATION = [
    {
        "feature_group": "Jurisdiction",
        "source_fields": "jurisdiction; victim.country.*",
        "proposed_transformation": (
            "Use normalized jurisdiction as the primary categorical "
            "feature. Retain Unassigned as a distinct category."
        ),
        "missing_data_treatment": (
            "Do not infer or impute missing jurisdiction assignments."
        ),
        "governance_controls": (
            "Do not use normalized jurisdiction and its underlying "
            "country flags together without a documented reason. "
            "Assess geographic reporting bias."
        ),
        "permitted_analytical_use": (
            "Descriptive analysis; clustering; conditional model input."
        ),
        "approval_status": "CONDITIONAL",
    },
    {
        "feature_group": "Industry",
        "source_fields": "victim.industry.name; victim.industry",
        "proposed_transformation": (
            "Prefer victim.industry.name for sector-level grouping. "
            "Preserve detailed industry codes as strings."
        ),
        "missing_data_treatment": (
            "Retain Unknown as a distinct category. Do not automatically "
            "pad, truncate or infer industry codes."
        ),
        "governance_controls": (
            "Avoid redundant use of industry category and detailed code. "
            "Review special and non-standard codes before sector inference."
        ),
        "permitted_analytical_use": (
            "Descriptive sector analysis; clustering; conditional model input."
        ),
        "approval_status": "CONDITIONAL",
    },
    {
        "feature_group": "Temporal",
        "source_fields": (
            "incident_date; timeline.incident.year; "
            "timeline.incident.month; timeline.incident.day"
        ),
        "proposed_transformation": (
            "Parse valid incident dates and derive year, month and "
            "other justified temporal features."
        ),
        "missing_data_treatment": (
            "Do not impute missing incident dates. Keep undated records "
            "available for non-temporal analysis."
        ),
        "governance_controls": (
            "Disclose date coverage and snapshot period. Assess "
            "incomplete reporting periods and historical heterogeneity."
        ),
        "permitted_analytical_use": (
            "Temporal descriptive analysis; conditional clustering."
        ),
        "approval_status": "CONDITIONAL",
    },
    {
        "feature_group": "Incident Narrative",
        "source_fields": "summary",
        "proposed_transformation": (
            "Assess text quality before tokenization, normalization, "
            "vectorization or other NLP transformations."
        ),
        "missing_data_treatment": (
            "Keep missing narratives identifiable. Do not fabricate "
            "or automatically generate replacement incident narratives."
        ),
        "governance_controls": (
            "Screen for personal or sensitive information, identifiers, "
            "target leakage, inconsistent narrative quality and "
            "historical language variation."
        ),
        "permitted_analytical_use": (
            "Exploratory NLP; conditional clustering and text analysis."
        ),
        "approval_status": "CONDITIONAL",
    },
    {
        "feature_group": "Incident Status",
        "source_fields": (
            "incident_status; security_incident.Confirmed; "
            "security_incident.Suspected; security_incident.Near miss; "
            "security_incident.False positive"
        ),
        "proposed_transformation": (
            "Retain for source-level descriptive analysis and "
            "data-quality review only."
        ),
        "missing_data_treatment": (
            "Preserve source classifications and document their meaning."
        ),
        "governance_controls": (
            "Exclude all status fields from model inputs. Do not "
            "interpret VCDB classifications as legal breach findings. "
            "No supervised status-prediction target is approved."
        ),
        "permitted_analytical_use": (
            "Descriptive analysis and source-level validation only."
        ),
        "approval_status": "PROHIBITED_AS_MODEL_INPUT",
    },
    {
        "feature_group": "Identifiers and Source Metadata",
        "source_fields": (
            "incident_id; source_record_id; source_row_number; "
            "reference; source_id; schema_name; schema_version"
        ),
        "proposed_transformation": (
            "Retain for traceability, reconciliation and source "
            "investigation. Do not encode as predictive features."
        ),
        "missing_data_treatment": (
            "Preserve missing source metadata and report completeness."
        ),
        "governance_controls": (
            "Use source_record_id as the internal record key. "
            "Do not assume incident_id is unique. Prevent identifier "
            "memorisation and train-test leakage."
        ),
        "permitted_analytical_use": (
            "Traceability, audit and reconciliation only."
        ),
        "approval_status": "PROHIBITED_AS_MODEL_INPUT",
    },
    {
        "feature_group": "Data Quality Indicators",
        "source_fields": (
            "duplicate_incident_id; duplicate_incident_id_count; "
            "has_incident_id; has_reference; has_summary"
        ),
        "proposed_transformation": (
            "Use for data-quality monitoring, filtering decisions "
            "and documented sensitivity analysis."
        ),
        "missing_data_treatment": (
            "Preserve the original indicators and their derivation."
        ),
        "governance_controls": (
            "Do not allow data-quality indicators to become accidental "
            "proxies for source, reporting process or target outcome."
        ),
        "permitted_analytical_use": (
            "Data-quality assessment and controlled sensitivity analysis."
        ),
        "approval_status": "PROHIBITED_AS_DEFAULT_MODEL_INPUT",
    },
    {
        "feature_group": "Supervised Learning Target",
        "source_fields": "No approved target field",
        "proposed_transformation": (
            "Define a separate, defensible prediction objective and "
            "validated target before supervised model development."
        ),
        "missing_data_treatment": (
            "Establish target completeness and label-quality criteria "
            "before any training dataset is created."
        ),
        "governance_controls": (
            "Document target definition, label provenance, class balance, "
            "temporal validity, leakage risks and evaluation criteria."
        ),
        "permitted_analytical_use": (
            "No supervised model training until target approval."
        ),
        "approval_status": "NOT_APPROVED",
    },
]


def main():
    result = pd.DataFrame(SPECIFICATION)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nIRON SHIELD | FEATURE ENGINEERING SPECIFICATION")
    print("=" * 70)

    print(f"Feature groups documented: {len(result)}")

    print("\nFEATURE ENGINEERING CONTROLS")
    print("-" * 70)

    print(
        result[
            ["feature_group", "approval_status"]
        ].to_string(index=False)
    )

    print("\nOUTPUT")
    print("-" * 70)
    print(OUTPUT_FILE.relative_to(PROJECT_ROOT))

    print("\nFEATURE ENGINEERING SPECIFICATION GENERATED")


if __name__ == "__main__":
    main()
