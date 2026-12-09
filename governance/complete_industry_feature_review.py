
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REGISTER = (
    ROOT
    / "governance"
    / "iron_shield_feature_review_evidence_register.csv"
)

OBJECTIVE = "OBJ-01"
FEATURE = "victim.industry.name"
REVIEW_OUTCOME = "COMPLETED_PENDING_APPROVAL"

REVIEWS = {
    "business_relevance": {
        "status": "business_relevance_status",
        "finding": "business_relevance_findings",
        "evidence": "business_relevance_evidence_reference",
        "text": (
            "The broad victim industry category is relevant for retrospective "
            "sector-level grouping, descriptive analysis and exploratory clustering. "
            "The available evidence does not establish verified threat typologies, "
            "causal relationships or industry-specific incident probabilities."
        ),
        "refs": (
            "governance/iron_shield_feature_review_evidence_register.csv (OBJ-01 context); "
            "governance/iron_shield_feature_candidate_profile.csv; "
            "data/processed/vcdb_normalized.csv"
        ),
    },
    "data_quality": {
        "status": "data_quality_status",
        "finding": "data_quality_findings",
        "evidence": "data_quality_evidence_reference",
        "text": (
            "The normalized dataset contains 11,730 records and 21 broad industry "
            "categories, with zero missing values in this field. Row-by-row comparison "
            "confirmed exact preservation of victim.industry.name between the raw and "
            "normalized datasets. The ingestion process applies no industry-specific "
            "transformation. This supports data integrity, not independent confirmation "
            "that the source classifications are correct."
        ),
        "refs": (
            "data/raw/vcdb/vcdb.csv; data/processed/vcdb_normalized.csv; "
            "ingestion/vcdb_ingestion.py; "
            "governance/iron_shield_feature_candidate_profile.csv"
        ),
    },
    "representation": {
        "status": "representation_status",
        "finding": "representation_findings",
        "evidence": "representation_evidence_reference",
        "text": (
            "The field is nominal categorical data and must not be treated as ordinal "
            "or continuous. One-hot encoding may be evaluated as a candidate approach, "
            "but is not approved for model training. Unknown must remain distinguishable. "
            "Sparse categories require separate sensitivity assessment rather than "
            "automatic merging or imputation."
        ),
        "refs": (
            "governance/iron_shield_feature_candidate_profile.csv; "
            "governance/iron_shield_industry_code_dependency_audit.csv"
        ),
    },
    "bias_and_representativeness": {
        "status": "bias_and_representativeness_status",
        "finding": "bias_and_representativeness_findings",
        "evidence": "bias_and_representativeness_evidence_reference",
        "text": (
            "Healthcare represents 24.31% and Public represents 21.72% of records; "
            "together they account for 46.03%. The observed distribution may reflect "
            "source coverage, reporting and collection effects. No independent "
            "benchmark establishes representativeness. These proportions must not be "
            "interpreted as comparative industry risk or incident prevalence."
        ),
        "refs": (
            "governance/iron_shield_feature_candidate_profile.csv; "
            "governance/iron_shield_industry_code_dependency_audit.csv; "
            "data/processed/vcdb_normalized.csv"
        ),
    },
    "feature_dependencies": {
        "status": "feature_dependencies_status",
        "finding": "feature_dependencies_findings",
        "evidence": "feature_dependencies_evidence_reference",
        "text": (
            "The taxonomy audit identifies 927 distinct detailed industry codes, each "
            "mapped to one broad category in the current dataset snapshot. Preserve "
            "the broad category and detailed code unchanged for traceability. Prefer "
            "the broad category for sector grouping. Using both as model inputs by "
            "default could duplicate or overweight industry information. Any combined "
            "use requires separate justification and validation."
        ),
        "refs": (
            "governance/iron_shield_industry_code_dependency_audit.csv; "
            "governance/feature_dependency_assessment.csv; "
            "governance/feature_engineering_spec.py; "
            "ingestion/vcdb_ingestion.py"
        ),
    },
    "leakage_and_temporal_validity": {
        "status": "leakage_and_temporal_validity_status",
        "finding": "leakage_and_temporal_validity_findings",
        "evidence": "leakage_and_temporal_validity_evidence_reference",
        "text": (
            "The ingestion process retains the industry field but does not establish "
            "whether this information was available at a hypothetical prediction "
            "decision point. Contemporaneous availability has not been demonstrated. "
            "Current use is limited to retrospective and exploratory analysis. "
            "Predictive use requires point-in-time evidence and a separately approved "
            "validation design."
        ),
        "refs": (
            "ingestion/vcdb_ingestion.py; "
            "governance/iron_shield_feature_review_evidence_register.csv (OBJ-01 context); "
            "data/processed/vcdb_normalized.csv"
        ),
    },
}


def main():
    if not REGISTER.exists():
        raise FileNotFoundError(f"Evidence register not found: {REGISTER}")

    df = pd.read_csv(REGISTER, dtype=str).fillna("")

    required_columns = [
        "objective_id",
        "field_name",
        "review_outcome",
        "model_training_approval",
        "reviewer_name",
        "review_date",
        "reviewer_rationale",
        "approval_authority",
        "approval_date",
    ]

    for review in REVIEWS.values():
        required_columns.extend(
            [review["status"], review["finding"], review["evidence"]]
        )

    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    target = (
        (df["objective_id"] == OBJECTIVE)
        & (df["field_name"] == FEATURE)
    )

    jurisdiction = (
        (df["objective_id"] == OBJECTIVE)
        & (df["field_name"] == "jurisdiction")
    )

    obj02 = df["objective_id"] == "OBJ-02"

    if int(target.sum()) != 1:
        raise ValueError("Expected exactly one OBJ-01 industry record.")

    if int(jurisdiction.sum()) != 1:
        raise ValueError("Expected exactly one OBJ-01 jurisdiction record.")

    if df.loc[jurisdiction, "review_outcome"].iloc[0] != REVIEW_OUTCOME:
        raise ValueError("Completed jurisdiction review is not in expected state.")

    if int(obj02.sum()) != 2:
        raise ValueError("Expected exactly two OBJ-02 records.")

    if not (df.loc[obj02, "review_outcome"] == "PENDING").all():
        raise ValueError("OBJ-02 records are not both pending.")

    if df.loc[target, "review_outcome"].iloc[0] != "PENDING":
        raise ValueError("Industry review is not pending; stopping safely.")

    if df.loc[target, "model_training_approval"].iloc[0] != "NOT_APPROVED":
        raise ValueError("Training approval is not NOT_APPROVED; stopping safely.")

    blank_fields = [
        "reviewer_name",
        "review_date",
        "reviewer_rationale",
        "approval_authority",
        "approval_date",
    ]

    for column in blank_fields:
        if df.loc[target, column].iloc[0] != "":
            raise ValueError(f"{column} is already populated; stopping safely.")

    for review in REVIEWS.values():
        if df.loc[target, review["status"]].iloc[0] != "PENDING":
            raise ValueError(
                f"{review['status']} is not PENDING; stopping safely."
            )

    for review in REVIEWS.values():
        df.loc[target, review["status"]] = "COMPLETED"
        df.loc[target, review["finding"]] = review["text"]
        df.loc[target, review["evidence"]] = review["refs"]

    df.loc[target, "review_outcome"] = REVIEW_OUTCOME

    df.to_csv(REGISTER, index=False)

    verified = pd.read_csv(REGISTER, dtype=str).fillna("")
    updated = verified.loc[target].iloc[0]

    for review in REVIEWS.values():
        assert updated[review["status"]] == "COMPLETED"
        assert updated[review["finding"]].strip()
        assert updated[review["evidence"]].strip()

    assert updated["review_outcome"] == REVIEW_OUTCOME
    assert updated["model_training_approval"] == "NOT_APPROVED"

    print("IRON SHIELD | INDUSTRY FEATURE REVIEW UPDATE")
    print("=" * 60)
    print("Updated: OBJ-01 / victim.industry.name")
    print("Completed review dimensions:", len(REVIEWS))
    print("Review outcome:", updated["review_outcome"])
    print("Model training approval:", updated["model_training_approval"])
    print("Reviewer and approval fields: left blank")
    print("OBJ-01 jurisdiction and OBJ-02 records: preserved")
    print("Post-update verification: PASS")


if __name__ == "__main__":
    main()
