from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PROFILE = ROOT / "governance" / "iron_shield_source_field_profile.csv"
REGISTER = ROOT / "governance" / "iron_shield_feature_suitability_register.csv"

profile = pd.read_csv(PROFILE)
register = pd.read_csv(REGISTER)

checks = []


def check(name, condition, detail):
    checks.append({
        "check": name,
        "result": "PASS" if condition else "FAIL",
        "detail": detail,
    })


check(
    "All source fields represented",
    len(register) == len(profile) == 493,
    f"Profile={len(profile)}, register={len(register)}",
)

check(
    "No duplicate field names",
    register["field_name"].is_unique,
    f"Unique fields={register['field_name'].nunique()}",
)

check(
    "Field names match source profile",
    set(register["field_name"]) == set(profile["field_name"]),
    "Register and profile field sets compared",
)

check(
    "No missing governance decisions",
    register["suitability_decision"].notna().all(),
    f"Missing={register['suitability_decision'].isna().sum()}",
)

check(
    "No missing model approval decisions",
    register["model_training_approval"].notna().all(),
    f"Missing={register['model_training_approval'].isna().sum()}",
)

check(
    "No fields prematurely approved for training",
    register["model_training_approval"].eq("NOT_APPROVED").all(),
    "All fields remain subject to formal approval",
)

check(
    "Constant fields excluded",
    (
        register.loc[
            register["positive_count"].eq(0),
            "suitability_decision"
        ].eq("EXCLUDE_CONSTANT_IN_CURRENT_SNAPSHOT").all()
    ),
    "Zero-positive binary fields checked",
)

check(
    "Discovery taxonomy overlap documented",
    register.loc[
        register["field_name"].isin([
            "discovery_method.Unknown",
            "discovery_method.unknown",
        ]),
        "suitability_decision"
    ].eq("REVIEW_TAXONOMY_OVERLAP").all(),
    "Both overlapping fields retain review status",
)

check(
    "Impact fields restricted to retrospective use",
    register.loc[
        register["domain"].eq("IMPACT")
        & register["positive_count"].notna()
        & register["positive_count"].gt(0),
        "permitted_analytical_use"
    ].eq("Historical impact analysis").all(),
    "Active impact indicators checked",
)

lifecycle = register[
    register["domain"].eq("LIFECYCLE")
]

lifecycle_indicators = lifecycle[
    lifecycle["positive_count"].notna()
    & lifecycle["positive_count"].gt(0)
]

lifecycle_constant = lifecycle[
    lifecycle["positive_count"].notna()
    & lifecycle["positive_count"].eq(0)
]

lifecycle_durations = lifecycle[
    lifecycle["positive_count"].isna()
]

check(
    "Lifecycle unit indicators restricted to retrospective use",
    lifecycle_indicators[
        "permitted_analytical_use"
    ].eq("Historical incident lifecycle analysis").all(),
    "Binary lifecycle unit indicators checked",
)

check(
    "Constant-zero lifecycle indicators excluded",
    lifecycle_constant[
        "suitability_decision"
    ].eq("EXCLUDE_CONSTANT_IN_CURRENT_SNAPSHOT").all(),
    f"Constant-zero lifecycle fields checked: {len(lifecycle_constant)}",
)

check(
    "Numeric lifecycle durations restricted to retrospective use",
    lifecycle_durations[
        "permitted_analytical_use"
    ].eq("Historical duration analysis").all(),
    "Numeric lifecycle duration fields checked",
)

results = pd.DataFrame(checks)

print("IRON SHIELD | FEATURE SUITABILITY REGISTER VALIDATION")
print("=" * 75)
print(results.to_string(index=False))

passed = int(results["result"].eq("PASS").sum())
failed = int(results["result"].eq("FAIL").sum())

print("\nVALIDATION SUMMARY")
print("-" * 75)
print(f"Checks passed: {passed}")
print(f"Checks failed: {failed}")
print(f"Total checks: {len(results)}")

if failed:
    raise SystemExit("FEATURE SUITABILITY REGISTER VALIDATION FAILED")

print("\nFEATURE SUITABILITY REGISTER VALIDATION PASSED")
