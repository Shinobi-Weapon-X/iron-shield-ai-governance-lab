from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REGISTER_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_review_evidence_register.csv"
)

DECISION_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_selection_decision_register.csv"
)

EXPECTED_PAIRS = {
    ("OBJ-01", "jurisdiction"),
    ("OBJ-01", "victim.industry.name"),
    ("OBJ-02", "jurisdiction"),
    ("OBJ-02", "victim.industry.name"),
}

DIMENSIONS = [
    "business_relevance",
    "data_quality",
    "representation",
    "bias_and_representativeness",
    "feature_dependencies",
    "leakage_and_temporal_validity",
]

checks = []


def check(name, condition, detail):
    checks.append({
        "check": name,
        "result": "PASS" if condition else "FAIL",
        "detail": detail,
    })


if not REGISTER_FILE.exists():
    raise FileNotFoundError(REGISTER_FILE)

if not DECISION_FILE.exists():
    raise FileNotFoundError(DECISION_FILE)

register = pd.read_csv(REGISTER_FILE, low_memory=False)
decisions = pd.read_csv(DECISION_FILE, low_memory=False)

required_columns = [
    "objective_id",
    "objective_name",
    "field_name",
    "proposed_disposition",
    "objective_context",
    "feature_specific_review_focus",
    "review_outcome",
    "reviewer_name",
    "review_date",
    "reviewer_rationale",
    "approval_authority",
    "approval_date",
    "model_training_approval",
]

for dimension in DIMENSIONS:
    required_columns.extend([
        f"{dimension}_requirement",
        f"{dimension}_status",
        f"{dimension}_findings",
        f"{dimension}_evidence_reference",
    ])

check(
    "All required evidence register columns present",
    set(required_columns).issubset(register.columns),
    f"Required={len(required_columns)}, available={len(register.columns)}",
)

actual_pairs = set(
    zip(register["objective_id"], register["field_name"])
)

check(
    "Exactly four expected objective-feature records",
    len(register) == 4 and actual_pairs == EXPECTED_PAIRS,
    f"Records={len(register)}, pairs={sorted(actual_pairs)}",
)

check(
    "No duplicate objective-feature records",
    not register.duplicated(
        subset=["objective_id", "field_name"]
    ).any(),
    f"Duplicates={int(register.duplicated(subset=['objective_id', 'field_name']).sum())}",
)

check(
    "All records originate from eligible decision register entries",
    register["proposed_disposition"].eq(
        "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT"
    ).all(),
    f"Dispositions={register['proposed_disposition'].value_counts().to_dict()}",
)

decision_pairs = decisions[
    decisions["proposed_disposition"].eq(
        "ELIGIBLE_FOR_TECHNICAL_ASSESSMENT"
    )
][["objective_id", "field_name"]]

decision_pair_set = set(
    zip(decision_pairs["objective_id"], decision_pairs["field_name"])
)

check(
    "Evidence records reconcile to decision register",
    actual_pairs == decision_pair_set,
    f"Decision candidates={len(decision_pair_set)}",
)

for dimension in DIMENSIONS:
    status_column = f"{dimension}_status"
    findings_column = f"{dimension}_findings"
    evidence_column = f"{dimension}_evidence_reference"
    requirement_column = f"{dimension}_requirement"

    check(
        f"{dimension}: all assessments pending",
        register[status_column].eq("PENDING").all(),
        f"Statuses={register[status_column].value_counts().to_dict()}",
    )

    check(
        f"{dimension}: review requirements populated",
        register[requirement_column].notna().all()
        and register[requirement_column].astype("string").str.strip().ne("").all(),
        f"Missing={int(register[requirement_column].isna().sum())}",
    )

    findings_blank = (
        register[findings_column]
        .astype("string")
        .fillna("")
        .str.strip()
        .eq("")
        .all()
    )

    evidence_blank = (
        register[evidence_column]
        .astype("string")
        .fillna("")
        .str.strip()
        .eq("")
        .all()
    )

    check(
        f"{dimension}: no findings fabricated",
        findings_blank,
        "Findings remain blank pending actual assessment",
    )

    check(
        f"{dimension}: no evidence references fabricated",
        evidence_blank,
        "Evidence references remain blank",
    )

check(
    "All review outcomes remain pending",
    register["review_outcome"].eq("PENDING").all(),
    f"Outcomes={register['review_outcome'].value_counts().to_dict()}",
)

human_fields = [
    "reviewer_name",
    "review_date",
    "reviewer_rationale",
    "approval_authority",
    "approval_date",
]

human_fields_blank = all(
    register[column]
    .astype("string")
    .fillna("")
    .str.strip()
    .eq("")
    .all()
    for column in human_fields
)

check(
    "No reviewer identity or approval fabricated",
    human_fields_blank,
    "All human review and approval fields remain blank",
)

check(
    "No model training approval granted",
    register["model_training_approval"].eq("NOT_APPROVED").all(),
    f"Approvals={register['model_training_approval'].value_counts().to_dict()}",
)

results = pd.DataFrame(checks)

print("\nIRON SHIELD | FEATURE REVIEW EVIDENCE REGISTER VALIDATION")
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
    raise SystemExit("FEATURE REVIEW EVIDENCE REGISTER VALIDATION FAILED")

print("\nFEATURE REVIEW EVIDENCE REGISTER VALIDATION PASSED")
