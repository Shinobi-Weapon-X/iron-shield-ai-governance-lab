from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REGISTER_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_selection_decision_register.csv"
)

SPEC_FILE = (
    ROOT / "governance"
    / "iron_shield_objective_feature_specification.csv"
)

register = pd.read_csv(REGISTER_FILE, low_memory=False)
spec = pd.read_csv(SPEC_FILE, low_memory=False)

checks = []


def check(name, condition, detail):
    checks.append({
        "check": name,
        "result": "PASS" if condition else "FAIL",
        "detail": detail,
    })


expected_objectives = {"OBJ-01", "OBJ-02", "OBJ-05"}

eligible_disposition = "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT"

prohibited_classes = {
    "TRACEABILITY",
    "SOURCE_METADATA",
    "TARGET_OR_OUTCOME",
    "DATA_QUALITY",
}

# 1. Structural integrity.
required_columns = [
    "objective_id",
    "objective_name",
    "field_name",
    "proposed_disposition",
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

check(
    "All required decision register columns present",
    set(required_columns).issubset(register.columns),
    f"Required={len(required_columns)}, available={len(register.columns)}",
)

check(
    "Expected objectives present",
    set(register["objective_id"].unique()) == expected_objectives,
    f"Objectives={sorted(register['objective_id'].unique())}",
)

check(
    "No duplicate objective-field records",
    not register.duplicated(
        subset=["objective_id", "field_name"]
    ).any(),
    f"Duplicates={int(register.duplicated(subset=['objective_id', 'field_name']).sum())}",
)

check(
    "All objectives contain 553 unique fields",
    (
        register.groupby("objective_id")["field_name"].nunique().eq(553).all()
    ),
    f"Counts={register.groupby('objective_id')['field_name'].nunique().to_dict()}",
)

# 2. Reconciliation against the source specification.
key = ["objective_id", "field_name"]

merged = register.merge(
    spec,
    on=key,
    how="outer",
    suffixes=("_register", "_spec"),
    indicator=True,
)

check(
    "Register reconciles to original specification",
    merged["_merge"].eq("both").all(),
    f"Unmatched records={int(merged['_merge'].ne('both').sum())}",
)

check(
    "Original objective decisions preserved",
    (
        merged["objective_feature_decision_register"]
        == merged["objective_feature_decision_spec"]
    ).all(),
    "Objective feature decisions compared",
)

check(
    "Original governance rationales preserved",
    (
        merged["decision_rationale_register"]
        == merged["decision_rationale_spec"]
    ).all(),
    "Decision rationales compared",
)

check(
    "Original governance controls preserved",
    (
        merged["required_governance_controls_register"]
        == merged["required_governance_controls_spec"]
    ).all(),
    "Governance controls compared",
)

# 3. Human review controls.
check(
    "All records remain pending human review",
    register["review_status"].eq("PENDING_REVIEW").all(),
    f"Statuses={register['review_status'].value_counts().to_dict()}",
)

check(
    "No reviewer decisions pre-populated",
    register["reviewer_decision"].eq("PENDING").all(),
    f"Decisions={register['reviewer_decision'].value_counts().to_dict()}",
)

review_fields = [
    "reviewer_name",
    "review_date",
    "review_evidence_reference",
    "reviewer_rationale",
    "approval_authority",
    "approval_date",
]

review_fields_empty = all(
    register[column].astype("string").fillna("").str.strip().eq("").all()
    for column in review_fields
)

check(
    "Human review evidence fields remain blank",
    review_fields_empty,
    "No reviewer identity, evidence or approval was fabricated",
)

check(
    "No model training approval granted",
    register["model_training_approval"].eq("NOT_APPROVED").all(),
    f"Values={register['model_training_approval'].value_counts().to_dict()}",
)

# 4. Technical assessment eligibility.
eligible = register[
    register["proposed_disposition"].eq(eligible_disposition)
]

expected_core_fields = {
    "jurisdiction",
    "victim.industry.name",
}

for objective_id in ["OBJ-01", "OBJ-02"]:
    objective_eligible = eligible[
        eligible["objective_id"].eq(objective_id)
    ]

    check(
        f"{objective_id} eligibility limited to core dimensions",
        set(objective_eligible["field_name"]) == expected_core_fields,
        f"Eligible fields={sorted(objective_eligible['field_name'].tolist())}",
    )

check(
    "No prohibited feature classes eligible",
    not eligible["feature_class"].isin(prohibited_classes).any(),
    f"Eligible records={len(eligible)}",
)

check(
    "No retrospective-only fields eligible",
    not eligible["source_suitability_decision"].eq(
        "CONDITIONAL_RETROSPECTIVE_ONLY"
    ).any(),
    f"Eligible records={len(eligible)}",
)

# 5. Descriptive trend analysis.
trend = register[register["objective_id"].eq("OBJ-05")]

expected_trend_fields = {
    "incident_year",
    "incident_quarter",
    "incident_month",
    "incident_date",
    "incident_day_of_week",
    "jurisdiction",
    "victim.industry.name",
}

trend_dispositions = {
    "DESCRIPTIVE_ANALYSIS_CANDIDATE",
    "DESCRIPTIVE_DATE_SOURCE_CANDIDATE",
    "OPTIONAL_DESCRIPTIVE_ANALYSIS",
    "OPTIONAL_DESCRIPTIVE_STRATIFICATION",
}

trend_selected = trend[
    trend["proposed_disposition"].isin(trend_dispositions)
]

check(
    "Trend analysis retains exactly seven descriptive fields",
    set(trend_selected["field_name"]) == expected_trend_fields
    and len(trend_selected) == 7,
    f"Selected={len(trend_selected)}",
)

check(
    "Trend analysis contains no predictive approval",
    trend["model_training_approval"].eq("NOT_APPROVED").all(),
    "Descriptive analysis only",
)

# 6. Review requirements.
check(
    "Every record has a review requirement",
    register["review_requirement"].notna().all()
    and register["review_requirement"].astype(str).str.strip().ne("").all(),
    f"Missing={int(register['review_requirement'].isna().sum())}",
)

check(
    "Every proposed disposition has a review status",
    register["proposed_disposition"].notna().all()
    and register["review_status"].notna().all(),
    "Disposition and status completeness checked",
)

results = pd.DataFrame(checks)

print("\nIRON SHIELD | FEATURE SELECTION DECISION REGISTER VALIDATION")
print("=" * 95)
print(results.to_string(index=False))

passed = int(results["result"].eq("PASS").sum())
failed = int(results["result"].eq("FAIL").sum())

print("\nVALIDATION SUMMARY")
print("-" * 95)
print(f"Checks passed: {passed}")
print(f"Checks failed: {failed}")
print(f"Total checks: {len(results)}")

if failed:
    print("\nVALIDATION FAILED")
    raise SystemExit(1)

print("\nFEATURE SELECTION DECISION REGISTER VALIDATION PASSED")
