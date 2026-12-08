from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_objective_feature_specification.csv"
)

OUTPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_selection_decision_register.csv"
)


DISPOSITION_MAP = {
    "CONDITIONAL_CORE_CANDIDATE":
        "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT",

    "CONDITIONAL_FEATURE_REVIEW":
        "REQUIRES_DOMAIN_AND_TECHNICAL_REVIEW",

    "OPTIONAL_SENSITIVITY_ONLY":
        "SENSITIVITY_ANALYSIS_ONLY",

    "DEFER_LOW_PREVALENCE":
        "DEFER_PENDING_PREVALENCE_REVIEW",

    "DEFER_SEMANTIC_REVIEW":
        "REQUIRES_SEMANTIC_REVIEW",

    "DEFER_TEXT_REVIEW":
        "SEPARATE_TEXT_AND_PRIVACY_REVIEW",

    "DEFER_TAXONOMY_REVIEW":
        "REQUIRES_TAXONOMY_REVIEW",

    "EXCLUDE_CONSTANT":
        "EXCLUDED_CONSTANT_IN_CURRENT_SNAPSHOT",

    "EXCLUDE_RETROSPECTIVE_ONLY":
        "EXCLUDED_RETROSPECTIVE_INFORMATION",

    "PROHIBITED_MODEL_INPUT":
        "PROHIBITED_GOVERNANCE_INPUT",

    "EXCLUDE_NOT_APPROVED":
        "NOT_APPROVED_FOR_OBJECTIVE",

    "DESCRIPTIVE_PRIMARY_DIMENSION":
        "DESCRIPTIVE_ANALYSIS_CANDIDATE",

    "DESCRIPTIVE_DATE_SOURCE":
        "DESCRIPTIVE_DATE_SOURCE_CANDIDATE",

    "OPTIONAL_DESCRIPTIVE_BREAKDOWN":
        "OPTIONAL_DESCRIPTIVE_ANALYSIS",

    "OPTIONAL_DESCRIPTIVE_STRATIFIER":
        "OPTIONAL_DESCRIPTIVE_STRATIFICATION",

    "EXCLUDE_FROM_INITIAL_TREND_ANALYSIS":
        "EXCLUDED_FROM_INITIAL_TREND_ANALYSIS",
}


REVIEW_REQUIREMENTS = {
    "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT":
        "Assess encoding, missingness, feature stability, dependency and leakage before any experiment.",

    "REQUIRES_DOMAIN_AND_TECHNICAL_REVIEW":
        "Obtain domain justification and assess prevalence, dependencies, encoding and analytical value.",

    "SENSITIVITY_ANALYSIS_ONLY":
        "Assess separately through controlled sensitivity analysis. Do not include in the default feature set.",

    "DEFER_PENDING_PREVALENCE_REVIEW":
        "Review rarity, stability, potential distance distortion and whether grouping is defensible.",

    "REQUIRES_SEMANTIC_REVIEW":
        "Confirm field meaning, measurement method, interpretation and suitability with a domain reviewer.",

    "SEPARATE_TEXT_AND_PRIVACY_REVIEW":
        "Require separate narrative quality, privacy, sensitive-data, leakage and NLP governance assessment.",

    "REQUIRES_TAXONOMY_REVIEW":
        "Resolve taxonomy overlap and inconsistent category representation before analytical use.",

    "EXCLUDED_CONSTANT_IN_CURRENT_SNAPSHOT":
        "Exclude from the current analytical snapshot. Reassess only if source characteristics change.",

    "EXCLUDED_RETROSPECTIVE_INFORMATION":
        "Exclude because the field may describe information unavailable at the intended decision point.",

    "PROHIBITED_GOVERNANCE_INPUT":
        "Do not use as a model input. Retain only for permitted traceability, audit or data-quality purposes.",

    "NOT_APPROVED_FOR_OBJECTIVE":
        "No feature selection approval has been granted for this objective.",

    "DESCRIPTIVE_ANALYSIS_CANDIDATE":
        "Assess data completeness, reporting consistency and temporal interpretation before descriptive use.",

    "DESCRIPTIVE_DATE_SOURCE_CANDIDATE":
        "Validate date parsing, missingness and source-date meaning before aggregation.",

    "OPTIONAL_DESCRIPTIVE_ANALYSIS":
        "Use only as an optional descriptive breakdown after data-quality review.",

    "OPTIONAL_DESCRIPTIVE_STRATIFICATION":
        "Assess category consistency and reporting bias before stratification.",

    "EXCLUDED_FROM_INITIAL_TREND_ANALYSIS":
        "Exclude from the initial descriptive trend analysis.",
}


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Objective feature specification not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    required_columns = [
        "objective_id",
        "objective_name",
        "field_name",
        "objective_feature_decision",
        "decision_rationale",
        "required_governance_controls",
        "model_training_approval",
        "source_suitability_decision",
        "positive_prevalence_pct",
        "feature_class",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    unknown_decisions = sorted(
        set(df["objective_feature_decision"].dropna())
        - set(DISPOSITION_MAP)
    )

    if unknown_decisions:
        raise ValueError(
            f"Unmapped objective decisions: {unknown_decisions}"
        )

    register = df.copy()

    register["proposed_disposition"] = (
        register["objective_feature_decision"]
        .map(DISPOSITION_MAP)
    )

    register["review_requirement"] = (
        register["proposed_disposition"]
        .map(REVIEW_REQUIREMENTS)
    )

    # Human review fields intentionally remain uncompleted.
    register["review_status"] = "PENDING_REVIEW"
    register["reviewer_decision"] = "PENDING"
    register["reviewer_name"] = ""
    register["review_date"] = ""
    register["review_evidence_reference"] = ""
    register["reviewer_rationale"] = ""
    register["approval_authority"] = ""
    register["approval_date"] = ""

    # No feature is approved for model training by this register.
    register["model_training_approval"] = "NOT_APPROVED"

    output_columns = [
        "objective_id",
        "objective_name",
        "field_name",
        "feature_class",
        "source_suitability_decision",
        "positive_prevalence_pct",
        "objective_feature_decision",
        "proposed_disposition",
        "decision_rationale",
        "required_governance_controls",
        "review_requirement",
        "review_status",
        "reviewer_decision",
        "reviewer_name",
        "review_date",
        "review_evidence_reference",
        "reviewer_rationale",
        "approval_authority",
        "approval_date",
        "model_training_approval",
    ]

    register = register[output_columns]

    register = register.sort_values(
        ["objective_id", "proposed_disposition", "field_name"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    register.to_csv(OUTPUT_FILE, index=False)

    print("\nIRON SHIELD | FEATURE SELECTION DECISION REGISTER")
    print("=" * 80)
    print(f"Objective-field records: {len(register):,}")
    print(f"Unique fields: {register['field_name'].nunique():,}")
    print(f"Objectives: {register['objective_id'].nunique():,}")
    print(
        "Pending human reviews:",
        int(register["review_status"].eq("PENDING_REVIEW").sum()),
    )
    print(
        "Training approvals:",
        register["model_training_approval"].value_counts().to_dict(),
    )

    for objective_id, group in register.groupby("objective_id"):
        objective_name = group["objective_name"].iloc[0]

        print(f"\n{objective_id} | {objective_name}")
        print("-" * 80)
        print(
            group["proposed_disposition"]
            .value_counts()
            .to_string()
        )

    print("\nOUTPUT")
    print("-" * 80)
    print(OUTPUT_FILE.relative_to(ROOT))
    print("\nFEATURE SELECTION DECISION REGISTER GENERATED")


if __name__ == "__main__":
    main()
