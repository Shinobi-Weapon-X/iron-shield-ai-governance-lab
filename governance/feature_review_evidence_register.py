from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_selection_decision_register.csv"
)

OUTPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_review_evidence_register.csv"
)


EXPECTED_PAIRS = {
    ("OBJ-01", "jurisdiction"),
    ("OBJ-01", "victim.industry.name"),
    ("OBJ-02", "jurisdiction"),
    ("OBJ-02", "victim.industry.name"),
}


ASSESSMENTS = {
    "business_relevance": (
        "Document why the feature is relevant to the stated analytical "
        "objective and what interpretation it can legitimately support."
    ),
    "data_quality": (
        "Assess completeness, missingness, inconsistent values, unknown "
        "categories and source-data reliability."
    ),
    "representation": (
        "Assess category distribution, encoding approach, sparsity and "
        "whether the representation could distort analytical results."
    ),
    "bias_and_representativeness": (
        "Assess reporting concentration, jurisdictional coverage, "
        "industry representation and limitations of the VCDB population."
    ),
    "feature_dependencies": (
        "Assess overlap, correlation, hierarchical relationships and "
        "potential duplication with other candidate features."
    ),
    "leakage_and_temporal_validity": (
        "Determine whether the information would be available at the "
        "intended analytical decision point and identify retrospective "
        "or post-event information risks."
    ),
}


OBJECTIVE_CONTEXT = {
    "OBJ-01": (
        "Historical Incident Pattern Discovery",
        "Assess whether the feature supports meaningful retrospective "
        "grouping of reported incidents without implying that clusters "
        "represent verified threat typologies."
    ),
    "OBJ-02": (
        "Unusual Incident Profile Detection",
        "Assess whether the feature supports interpretable historical "
        "screening while recognising that unusual profiles are not "
        "evidence of malicious activity or confirmed compromise."
    ),
}


FEATURE_CONTEXT = {
    "jurisdiction": (
        "Assess the reliability and interpretation of the normalized "
        "jurisdiction field. Review unassigned records, multi-jurisdiction "
        "source cases, reporting concentration and geographic coverage."
    ),
    "victim.industry.name": (
        "Assess the consistency and meaning of the broad victim industry "
        "classification. Review unknown categories, category concentration, "
        "taxonomy consistency and dependence on detailed industry codes."
    ),
}


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Decision register not found: {INPUT_FILE}"
        )

    decisions = pd.read_csv(INPUT_FILE, low_memory=False)

    required = {
        "objective_id",
        "objective_name",
        "field_name",
        "feature_class",
        "proposed_disposition",
        "decision_rationale",
        "review_requirement",
        "model_training_approval",
    }

    missing = sorted(required - set(decisions.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    selected = decisions[
        decisions["proposed_disposition"].eq(
            "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT"
        )
    ].copy()

    actual_pairs = set(
        zip(selected["objective_id"], selected["field_name"])
    )

    if actual_pairs != EXPECTED_PAIRS:
        raise ValueError(
            "Unexpected candidate records. "
            f"Expected={sorted(EXPECTED_PAIRS)}, "
            f"actual={sorted(actual_pairs)}"
        )

    if len(selected) != 4:
        raise ValueError(
            f"Expected four candidate records; found {len(selected)}"
        )

    for dimension, requirement in ASSESSMENTS.items():
        selected[f"{dimension}_requirement"] = requirement
        selected[f"{dimension}_status"] = "PENDING"
        selected[f"{dimension}_findings"] = ""
        selected[f"{dimension}_evidence_reference"] = ""

    selected["objective_context"] = selected["objective_id"].map(
        lambda value: OBJECTIVE_CONTEXT[value][1]
    )

    selected["feature_specific_review_focus"] = (
        selected["field_name"].map(FEATURE_CONTEXT)
    )

    selected["review_outcome"] = "PENDING"
    selected["reviewer_name"] = ""
    selected["review_date"] = ""
    selected["reviewer_rationale"] = ""
    selected["approval_authority"] = ""
    selected["approval_date"] = ""

    # Evidence assessment does not grant permission to train.
    selected["model_training_approval"] = "NOT_APPROVED"

    output_columns = [
        "objective_id",
        "objective_name",
        "field_name",
        "feature_class",
        "proposed_disposition",
        "decision_rationale",
        "review_requirement",
        "objective_context",
        "feature_specific_review_focus",
    ]

    for dimension in ASSESSMENTS:
        output_columns.extend([
            f"{dimension}_requirement",
            f"{dimension}_status",
            f"{dimension}_findings",
            f"{dimension}_evidence_reference",
        ])

    output_columns.extend([
        "review_outcome",
        "reviewer_name",
        "review_date",
        "reviewer_rationale",
        "approval_authority",
        "approval_date",
        "model_training_approval",
    ])

    register = selected[output_columns].sort_values(
        ["objective_id", "field_name"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    register.to_csv(OUTPUT_FILE, index=False)

    print("\nIRON SHIELD | FEATURE REVIEW EVIDENCE REGISTER")
    print("=" * 80)
    print(f"Evidence records: {len(register)}")
    print(f"Unique features: {register['field_name'].nunique()}")
    print(f"Objectives: {register['objective_id'].nunique()}")
    print(f"Assessment dimensions: {len(ASSESSMENTS)}")
    print(
        "Individual assessment statuses:",
        sum(
            register[f"{dimension}_status"].eq("PENDING").sum()
            for dimension in ASSESSMENTS
        ),
    )
    print(
        "Review outcomes:",
        register["review_outcome"].value_counts().to_dict(),
    )
    print(
        "Training approvals:",
        register["model_training_approval"].value_counts().to_dict(),
    )

    print("\nFEATURES UNDER REVIEW")
    print("-" * 80)

    for _, row in register.iterrows():
        print(
            f"{row['objective_id']} | {row['field_name']} | "
            f"{row['review_outcome']}"
        )

    print("\nOUTPUT")
    print("-" * 80)
    print(OUTPUT_FILE.relative_to(ROOT))
    print("\nFEATURE REVIEW EVIDENCE REGISTER GENERATED")


if __name__ == "__main__":
    main()
