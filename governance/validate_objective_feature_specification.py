from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_objective_feature_specification.csv"
)

df = pd.read_csv(INPUT_FILE, low_memory=False)

checks = []


def check(name, condition, detail):
    checks.append({
        "check": name,
        "result": "PASS" if condition else "FAIL",
        "detail": detail,
    })


expected_objectives = ["OBJ-01", "OBJ-02", "OBJ-05"]

expected_trend_fields = {
    "incident_year",
    "incident_quarter",
    "incident_month",
    "incident_date",
    "incident_day_of_week",
    "jurisdiction",
    "victim.industry.name",
}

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

check(
    "Required specification columns present",
    set(required_columns).issubset(df.columns),
    f"Required={len(required_columns)}, available={len(df.columns)}",
)

check(
    "Only approved objective definitions included",
    set(df["objective_id"].unique()) == set(expected_objectives),
    f"Objectives={sorted(df['objective_id'].unique())}",
)

check(
    "No duplicate objective-field combinations",
    not df.duplicated(
        subset=["objective_id", "field_name"]
    ).any(),
    f"Duplicate combinations={int(df.duplicated(subset=['objective_id', 'field_name']).sum())}",
)

field_counts = df.groupby("objective_id")["field_name"].nunique()

check(
    "All objectives assess the same field universe",
    field_counts.nunique() == 1,
    f"Unique fields per objective={field_counts.to_dict()}",
)

check(
    "All governance rationales populated",
    df["decision_rationale"].notna().all()
    & df["decision_rationale"].astype(str).str.strip().ne("").all(),
    f"Missing rationales={int(df['decision_rationale'].isna().sum())}",
)

check(
    "All governance controls populated",
    df["required_governance_controls"].notna().all()
    & df["required_governance_controls"].astype(str).str.strip().ne("").all(),
    f"Missing controls={int(df['required_governance_controls'].isna().sum())}",
)

check(
    "No objective feature approved for training",
    df["model_training_approval"].eq("NOT_APPROVED").all(),
    f"Approval values={df['model_training_approval'].value_counts().to_dict()}",
)

# Validate unsupervised objective decisions.
unsupervised = df[df["objective_id"].isin(["OBJ-01", "OBJ-02"])]

eligible_unsupervised = unsupervised[
    unsupervised["objective_feature_decision"].isin([
        "CONDITIONAL_CORE_CANDIDATE",
        "CONDITIONAL_FEATURE_REVIEW",
        "OPTIONAL_SENSITIVITY_ONLY",
    ])
]

check(
    "Unsupervised objectives contain the two core dimensions",
    all(
        set(["jurisdiction", "victim.industry.name"]).issubset(
            set(
                unsupervised[
                    unsupervised["objective_feature_decision"].eq(
                        "CONDITIONAL_CORE_CANDIDATE"
                    )
                ]["field_name"]
            )
        )
        for _ in ["OBJ-01", "OBJ-02"]
    ),
    "Core dimensions checked for both objectives",
)

check(
    "No prohibited feature classes in proposed unsupervised inputs",
    not eligible_unsupervised["feature_class"].isin([
        "TRACEABILITY",
        "SOURCE_METADATA",
        "TARGET_OR_OUTCOME",
        "DATA_QUALITY",
    ]).any(),
    f"Proposed input rows={len(eligible_unsupervised)}",
)

check(
    "No retrospective-only fields in proposed unsupervised inputs",
    not eligible_unsupervised["source_suitability_decision"].eq(
        "CONDITIONAL_RETROSPECTIVE_ONLY"
    ).any(),
    "Retrospective-only suitability decisions checked",
)

# Low-prevalence review must be supported by the measured prevalence.
low_prevalence = unsupervised[
    unsupervised["objective_feature_decision"].eq(
        "DEFER_LOW_PREVALENCE"
    )
]

low_prevalence_values = pd.to_numeric(
    low_prevalence["positive_prevalence_pct"],
    errors="coerce",
)

check(
    "Low-prevalence deferrals meet the screening threshold",
    low_prevalence_values.notna().all()
    and low_prevalence_values.lt(1.0).all(),
    f"Fields checked={len(low_prevalence)}, threshold=below 1%",
)

check(
    "Low-prevalence deferrals originate from exploratory candidates",
    low_prevalence["source_suitability_decision"].eq(
        "CANDIDATE_EXPLORATORY_REVIEW"
    ).all(),
    f"Fields checked={len(low_prevalence)}",
)

# Validate descriptive trend specification.
trend = df[df["objective_id"].eq("OBJ-05")]

trend_selected = trend[
    trend["objective_feature_decision"].isin([
        "DESCRIPTIVE_PRIMARY_DIMENSION",
        "DESCRIPTIVE_DATE_SOURCE",
        "OPTIONAL_DESCRIPTIVE_BREAKDOWN",
        "OPTIONAL_DESCRIPTIVE_STRATIFIER",
    ])
]

check(
    "Trend analysis contains exactly seven selected fields",
    set(trend_selected["field_name"]) == expected_trend_fields
    and len(trend_selected) == 7,
    f"Selected fields={len(trend_selected)}",
)

check(
    "Trend analysis does not approve forecasting",
    trend["model_training_approval"].eq("NOT_APPROVED").all(),
    "Descriptive-only design retained",
)

# Verify that all proposed unsupervised inputs are still conditional.
check(
    "Unsupervised feature candidates remain conditional",
    eligible_unsupervised["objective_feature_decision"].isin([
        "CONDITIONAL_CORE_CANDIDATE",
        "CONDITIONAL_FEATURE_REVIEW",
        "OPTIONAL_SENSITIVITY_ONLY",
    ]).all(),
    f"Candidate rows={len(eligible_unsupervised)}",
)

results = pd.DataFrame(checks)

print("\nIRON SHIELD | OBJECTIVE FEATURE SPECIFICATION VALIDATION")
print("=" * 85)
print(results.to_string(index=False))

passed = int(results["result"].eq("PASS").sum())
failed = int(results["result"].eq("FAIL").sum())

print("\nVALIDATION SUMMARY")
print("-" * 85)
print(f"Checks passed: {passed}")
print(f"Checks failed: {failed}")
print(f"Total checks: {len(results)}")

if failed:
    print("\nVALIDATION FAILED")
    raise SystemExit(1)

print("\nOBJECTIVE FEATURE SPECIFICATION VALIDATION PASSED")
