from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vcdb_normalized.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "governance"
    / "iron_shield_feature_register.csv"
)


def classify_feature(column):
    """Assign analytical and governance treatment to each field."""

    # Original identifiers and source provenance
    if column in [
        "incident_id",
        "source_record_id",
        "source_row_number",
        "reference",
        "source_id",
    ]:
        return {
            "feature_class": "TRACEABILITY",
            "analytical_role": "Source identification and provenance",
            "predictive_use": "PROHIBITED",
            "target_use": "NO",
            "governance_treatment": (
                "Retain for auditability and source reconciliation. "
                "Do not use as predictive input."
            ),
        }

    # Source schema metadata
    if column in ["schema_name", "schema_version"]:
        return {
            "feature_class": "SOURCE_METADATA",
            "analytical_role": "Source schema identification",
            "predictive_use": "PROHIBITED",
            "target_use": "NO",
            "governance_treatment": (
                "Retain for provenance. Missing schema metadata must "
                "not be interpreted as incident risk."
            ),
        }

    # Source incident status and its underlying indicators
    if column == "incident_status" or column.startswith(
        "security_incident."
    ):
        return {
            "feature_class": "TARGET_OR_OUTCOME",
            "analytical_role": "Source-reported incident classification",
            "predictive_use": "PROHIBITED",
            "target_use": "CONDITIONAL",
            "governance_treatment": (
                "Potential target for a separately justified experiment. "
                "Exclude all source status indicators from model inputs "
                "when predicting incident_status. Not a legal breach "
                "determination."
            ),
        }

    # Geographic fields
    if column == "jurisdiction":
        return {
            "feature_class": "ANALYTICAL_DIMENSION",
            "analytical_role": "Normalized geographic grouping",
            "predictive_use": "CONDITIONAL",
            "target_use": "NO",
            "governance_treatment": (
                "Suitable for descriptive analysis. Account for "
                "reporting bias and preserve Unassigned records."
            ),
        }

    if column.startswith("victim.country."):
        return {
            "feature_class": "ANALYTICAL_DIMENSION",
            "analytical_role": "Original country indicator",
            "predictive_use": "CONDITIONAL",
            "target_use": "NO",
            "governance_treatment": (
                "Preserve original source indicators. Avoid redundant "
                "use alongside normalized jurisdiction without "
                "a documented modelling rationale."
            ),
        }

    # Temporal fields
    if column in [
        "incident_date",
        "timeline.incident.year",
        "timeline.incident.month",
        "timeline.incident.day",
    ]:
        return {
            "feature_class": "TEMPORAL",
            "analytical_role": "Incident time and period analysis",
            "predictive_use": "CONDITIONAL",
            "target_use": "NO",
            "governance_treatment": (
                "Retain original date components. Account for missing "
                "dates, historical periods and incomplete reporting "
                "coverage. Do not invent missing dates."
            ),
        }

    # Industry classification
    if column == "victim.industry.name":
        return {
            "feature_class": "ANALYTICAL_DIMENSION",
            "analytical_role": "Broad victim industry classification",
            "predictive_use": "CANDIDATE",
            "target_use": "NO",
            "governance_treatment": (
                "Preferred sector-level grouping. Preserve Unknown "
                "as a separate category and assess reporting bias. "
                "Treat as the default industry representation. Do not "
                "combine with the detailed industry code by default; "
                "document justification and evaluate redundancy first."
            ),
        }

    if column == "victim.industry":
        return {
            "feature_class": "ANALYTICAL_DIMENSION",
            "analytical_role": "Detailed victim industry code",
            "predictive_use": "CONDITIONAL",
            "target_use": "NO",
            "governance_treatment": (
                "Read as text. Preserve variable code lengths, 000 "
                "and non-standard values. Verify classification "
                "hierarchy before normalization."
            ),
        }

    # Incident narrative
    if column == "summary":
        return {
            "feature_class": "TEXT_ANALYTICS",
            "analytical_role": "Incident narrative and NLP candidate",
            "predictive_use": "CANDIDATE",
            "target_use": "NO",
            "governance_treatment": (
                "Assess text quality, historical language, possible "
                "sensitive information and target leakage. Use "
                "documented text preprocessing."
            ),
        }

    # Duplicate identifier indicators
    if column in [
        "duplicate_incident_id",
        "duplicate_incident_id_count",
    ]:
        return {
            "feature_class": "DATA_QUALITY",
            "analytical_role": "Duplicate identifier monitoring",
            "predictive_use": "PROHIBITED",
            "target_use": "NO",
            "governance_treatment": (
                "Use for reconciliation and data-quality monitoring. "
                "Do not interpret as cyber risk or predictive signal."
            ),
        }

    # Metadata availability indicators
    if column in [
        "has_incident_id",
        "has_reference",
        "has_summary",
    ]:
        return {
            "feature_class": "DATA_QUALITY",
            "analytical_role": "Source metadata availability",
            "predictive_use": "PROHIBITED",
            "target_use": "NO",
            "governance_treatment": (
                "Use for completeness monitoring. Availability of "
                "metadata is not evidence of incident severity."
            ),
        }

    return None


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Normalized dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
        dtype={"victim.industry": str},
    )

    records = []

    for column in df.columns:
        classification = classify_feature(column)

        if classification is None:
            raise ValueError(
                f"Unclassified dataset field: {column}"
            )

        missing = int(df[column].isna().sum())
        completeness = (
            (1 - missing / len(df)) * 100
            if len(df)
            else 0
        )

        records.append({
            "field_name": column,
            "data_type": str(df[column].dtype),
            "feature_class": classification["feature_class"],
            "analytical_role": classification["analytical_role"],
            "predictive_use": classification["predictive_use"],
            "target_use": classification["target_use"],
            "missing_records": missing,
            "completeness_pct": round(completeness, 2),
            "governance_treatment": classification[
                "governance_treatment"
            ],
        })

    register = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    register.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nIRON SHIELD | FEATURE REGISTER")
    print("=" * 65)
    print(f"Dataset records: {len(df):,}")
    print(f"Dataset fields: {len(df.columns):,}")
    print(f"Registered fields: {len(register):,}")
    print(
        "Unclassified fields: "
        f"{register['feature_class'].isna().sum()}"
    )

    print("\nFEATURE CLASS DISTRIBUTION")
    print("-" * 65)
    print(
        register["feature_class"]
        .value_counts()
        .to_string()
    )

    print("\nPREDICTIVE USE DISTRIBUTION")
    print("-" * 65)
    print(
        register["predictive_use"]
        .value_counts()
        .to_string()
    )

    print("\nOUTPUT")
    print("-" * 65)
    print(OUTPUT_FILE.relative_to(PROJECT_ROOT))
    print("\nFEATURE REGISTER GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
