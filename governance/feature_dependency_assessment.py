from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REGISTER = ROOT / "governance" / "iron_shield_feature_register.csv"
OUTPUT = ROOT / "governance" / "iron_shield_feature_dependency_assessment.csv"


def assess(row):
    field = str(row["field_name"])
    feature_class = str(row["feature_class"]).upper()
    predictive_use = str(row["predictive_use"]).upper()

    group = "Other analytical dimensions"
    dependency = "Assess relevance, correlation and proxy effects."
    leakage = "MODERATE"
    decision = "CONDITIONAL"
    rationale = "Requires use-case-specific validation."
    approval = (
        "Document prediction objective, prediction-time availability, "
        "data quality, bias and validation results."
    )

    if feature_class == "TARGET_OR_OUTCOME":
        group = "Incident outcome and status"
        dependency = "May directly encode the target or a post-event outcome."
        leakage = "HIGH"
        decision = "PROHIBITED_AS_DEFAULT_MODEL_INPUT"
        rationale = (
            "Do not use outcome indicators as inputs when predicting "
            "incident status or related outcomes."
        )
        approval = (
            "Define a separately approved target and exclude the target "
            "and its proxies from model inputs. Source status is not "
            "a legal breach determination."
        )

    elif feature_class == "TRACEABILITY":
        group = "Identifiers and source traceability"
        dependency = "Identifiers may enable memorisation or record-level shortcuts."
        leakage = "HIGH"
        decision = "PROHIBITED"
        rationale = "Traceability does not establish predictive relevance."
        approval = (
            "Exclude from model matrices. Retain for audit, lineage "
            "and source reconciliation."
        )

    elif feature_class == "SOURCE_METADATA":
        group = "Source and schema metadata"
        dependency = "May encode collection and reporting processes."
        leakage = "MODERATE"
        decision = "PROHIBITED"
        rationale = "Retain for provenance, not default risk inference."
        approval = (
            "Exclude from default inputs. Exceptional use requires "
            "prediction-time availability and reporting-bias assessment."
        )

    elif feature_class == "DATA_QUALITY":
        group = "Data quality and evidence availability"
        dependency = "Missingness may reflect collection or reporting practices."
        leakage = "MODERATE"
        decision = "PROHIBITED_AS_DEFAULT_MODEL_INPUT"
        rationale = "Quality indicators are governance controls by default."
        approval = (
            "Require a missingness hypothesis, bias analysis and proof "
            "of availability at the intended decision point."
        )

    elif field == "summary":
        group = "Incident narrative"
        dependency = "Narratives may contain post-event findings, identifiers or sensitive data."
        leakage = "HIGH"
        decision = "CONDITIONAL"
        rationale = "Unreviewed narratives are not approved as default model inputs."
        approval = (
            "Review temporal cut-off, outcome language, personal data, "
            "duplicates and source-specific language before NLP use."
        )

    elif field == "jurisdiction" or field.startswith("victim.country."):
        group = "Jurisdiction representation"
        dependency = "Normalized jurisdiction and country flags overlap."
        leakage = "MODERATE"
        decision = "CONDITIONAL"
        rationale = "Geography may proxy reporting coverage or legal context."
        approval = (
            "Select one geographic representation by default. Assess "
            "coverage, proxy effects and fairness before use."
        )

    elif field in {"victim.industry.name", "victim.industry"}:
        group = "Industry representation"
        dependency = (
            "Broad industry category and detailed industry code "
            "represent related information."
        )
        leakage = "MODERATE"

        if field == "victim.industry.name":
            decision = "CANDIDATE_REQUIRES_APPROVAL"
            rationale = "Preferred broad sector representation; reporting bias requires review."
            approval = (
                "Assess category support and Unknown handling. Do not "
                "combine with detailed industry code by default."
            )
        else:
            decision = "CONDITIONAL"
            rationale = "Detailed code is an alternative to the broad category."
            approval = (
                "Validate classification hierarchy and obtain model-specific "
                "approval. Preserve original codes as text."
            )

    elif feature_class == "TEMPORAL" or field.startswith("timeline.incident."):
        group = "Incident date and temporal representation"
        dependency = "Date components and normalized dates overlap."
        leakage = "HIGH"
        decision = "CONDITIONAL"
        rationale = "Incident timing may not be available at prediction time."
        approval = (
            "Define prediction timestamp, prove feature availability and "
            "use temporal validation splits. Exclude post-outcome dates."
        )

    elif predictive_use == "CANDIDATE":
        decision = "CANDIDATE_REQUIRES_APPROVAL"

    return {
        "field_name": field,
        "feature_class": feature_class,
        "predictive_use_in_register": predictive_use,
        "target_use_in_register": str(row["target_use"]),
        "dependency_group": group,
        "dependency_relationship": dependency,
        "leakage_risk": leakage,
        "model_input_decision": decision,
        "assessment_rationale": rationale,
        "approval_conditions": approval,
    }


def main():
    if not REGISTER.exists():
        raise FileNotFoundError(f"Register not found: {REGISTER}")

    register = pd.read_csv(REGISTER, dtype={"field_name": "string"})

    required = {
        "field_name",
        "feature_class",
        "predictive_use",
        "target_use",
    }

    missing = required.difference(register.columns)
    if missing:
        raise ValueError(f"Missing register columns: {sorted(missing)}")

    if register["field_name"].isna().any():
        raise ValueError("Feature names cannot be missing.")

    if register["field_name"].duplicated().any():
        raise ValueError("Feature names must be unique.")

    assessment = pd.DataFrame(
        [assess(row) for _, row in register.iterrows()]
    )

    if assessment["field_name"].tolist() != register["field_name"].tolist():
        raise AssertionError("Assessment does not match register coverage.")

    if assessment.isna().any().any():
        raise AssertionError("Assessment contains missing governance values.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    assessment.to_csv(OUTPUT, index=False)

    print("IRON SHIELD | FEATURE DEPENDENCY & LEAKAGE ASSESSMENT")
    print("=" * 65)
    print(f"Registered features: {len(register):,}")
    print(f"Features assessed: {len(assessment):,}")
    print(f"Dependency groups: {assessment['dependency_group'].nunique()}")

    print("\nMODEL INPUT DECISIONS")
    print("-" * 65)
    print(assessment["model_input_decision"].value_counts().to_string())

    print("\nLEAKAGE RISK DISTRIBUTION")
    print("-" * 65)
    print(assessment["leakage_risk"].value_counts().to_string())

    print("\nOUTPUT")
    print("-" * 65)
    try:
        display_path = OUTPUT.relative_to(ROOT)
    except ValueError:
        display_path = OUTPUT

    print(display_path)
    print("\nFEATURE DEPENDENCY ASSESSMENT GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
