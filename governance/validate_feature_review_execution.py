
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
REGISTER_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_review_evidence_register.csv"
)

DIMENSIONS = [
    "business_relevance",
    "data_quality",
    "representation",
    "bias_and_representativeness",
    "feature_dependencies",
    "leakage_and_temporal_validity",
]

COMPLETED_PAIRS = {
    ("OBJ-01", "jurisdiction"),
    ("OBJ-01", "victim.industry.name"),
}

PENDING_PAIRS = {
    ("OBJ-02", "jurisdiction"),
    ("OBJ-02", "victim.industry.name"),
}

EXPECTED_PAIRS = COMPLETED_PAIRS | PENDING_PAIRS

checks = []


def check(name, condition, detail):
    checks.append({
        "check": name,
        "result": "PASS" if condition else "FAIL",
        "detail": detail,
    })


def is_blank(value):
    return pd.isna(value) or not str(value).strip()


if not REGISTER_FILE.exists():
    raise FileNotFoundError(REGISTER_FILE)

df = pd.read_csv(REGISTER_FILE, low_memory=False)

actual_pairs = set(zip(df["objective_id"], df["field_name"]))

check(
    "Four expected objective-feature records retained",
    len(df) == 4 and actual_pairs == EXPECTED_PAIRS,
    f"Records={len(df)}, pairs={sorted(actual_pairs)}",
)

for pair in sorted(COMPLETED_PAIRS):
    target = df[
        (df["objective_id"] == pair[0])
        & (df["field_name"] == pair[1])
    ]

    check(
        f"{pair}: exactly one record",
        len(target) == 1,
        f"Matching records={len(target)}",
    )

    if len(target) != 1:
        continue

    row = target.iloc[0]

    for dimension in DIMENSIONS:
        status = row[f"{dimension}_status"]
        findings = row[f"{dimension}_findings"]
        evidence = row[f"{dimension}_evidence_reference"]

        check(
            f"{pair}: {dimension} completed",
            status == "COMPLETED",
            f"Status={status}",
        )

        check(
            f"{pair}: {dimension} findings populated",
            not is_blank(findings),
            "Finding is present" if not is_blank(findings)
            else "Finding missing",
        )

        check(
            f"{pair}: {dimension} evidence populated",
            not is_blank(evidence),
            "Evidence references are present"
            if not is_blank(evidence)
            else "Evidence references missing",
        )

    check(
        f"{pair}: overall review pending approval",
        row["review_outcome"] == "COMPLETED_PENDING_APPROVAL",
        f"Outcome={row['review_outcome']}",
    )

    check(
        f"{pair}: model training remains not approved",
        row["model_training_approval"] == "NOT_APPROVED",
        f"Approval={row['model_training_approval']}",
    )

    check(
        f"{pair}: approval authority and date remain unassigned",
        all(
            is_blank(row[column])
            for column in ["approval_authority", "approval_date"]
        ),
        "No approval authority or date has been fabricated",
    )

pending = df[
    df.apply(
        lambda row: (
            row["objective_id"], row["field_name"]
        ) in PENDING_PAIRS,
        axis=1,
    )
]

check(
    "Both OBJ-02 records remain pending",
    len(pending) == 2
    and set(zip(pending["objective_id"], pending["field_name"]))
    == PENDING_PAIRS
    and pending["review_outcome"].eq("PENDING").all(),
    f"Records={len(pending)}, outcomes={pending['review_outcome'].value_counts().to_dict()}",
)

for dimension in DIMENSIONS:
    statuses = pending[f"{dimension}_status"].eq("PENDING").all()

    findings_blank = (
        pending[f"{dimension}_findings"]
        .apply(is_blank)
        .all()
    )

    evidence_blank = (
        pending[f"{dimension}_evidence_reference"]
        .apply(is_blank)
        .all()
    )

    check(
        f"OBJ-02: {dimension} remains untouched",
        statuses and findings_blank and evidence_blank,
        "Both records remain pending with blank findings and evidence",
    )

check(
    "No model training approval granted anywhere",
    df["model_training_approval"].eq("NOT_APPROVED").all(),
    f"Approvals={df['model_training_approval'].value_counts().to_dict()}",
)

results = pd.DataFrame(checks)

print("\nIRON SHIELD | FEATURE REVIEW EXECUTION VALIDATION")
print("=" * 100)
print(results.to_string(index=False))

passed = int(results["result"].eq("PASS").sum())
failed = int(results["result"].eq("FAIL").sum())

print("\nVALIDATION SUMMARY")
print("-" * 100)
print(f"Checks passed: {passed}")
print(f"Checks failed: {failed}")
print(f"Total checks: {len(results)}")

if failed:
    raise SystemExit("FEATURE REVIEW EXECUTION VALIDATION FAILED")

print("\nFEATURE REVIEW EXECUTION VALIDATION PASSED")
