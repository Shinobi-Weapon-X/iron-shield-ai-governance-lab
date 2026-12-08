from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "governance" / "iron_shield_source_field_profile.csv"

OUTPUT = (
    ROOT
    / "governance"
    / "iron_shield_feature_suitability_register.csv"
)

if not INPUT.exists():
    raise FileNotFoundError(f"Profile not found: {INPUT}")

profile = pd.read_csv(INPUT)

rows = []

for _, record in profile.iterrows():
    field = record["field_name"]
    domain = record["domain"]
    dtype = record["data_type"]

    completeness = float(record["completeness_pct"])
    distinct = int(record["distinct_values"])
    non_missing = int(record["non_missing_count"])
    true_count = record["true_count"]

    prevalence = None
    decision = ""
    permitted_use = ""
    restriction = ""
    rationale = ""

    if pd.notna(true_count):
        true_count = int(true_count)
        prevalence = round(
            true_count / int(record["record_count"]) * 100,
            2
        )

        if true_count == 0 or distinct <= 1:
            decision = "EXCLUDE_CONSTANT_IN_CURRENT_SNAPSHOT"
            permitted_use = "Data quality documentation"
            restriction = (
                "Do not use as an analytical feature in this snapshot."
            )
            rationale = (
                "No observed variation or positive observations."
            )

        elif domain == "ACTION":
            decision = "CANDIDATE_EXPLORATORY_REVIEW"
            permitted_use = "Historical incident pattern analysis"
            restriction = (
                "Review taxonomy, feature dependencies and "
                "correlated one-hot categories."
            )
            rationale = (
                "Observed variation supports exploratory analysis."
            )

        elif domain == "ASSET":
            decision = "CANDIDATE_EXPLORATORY_REVIEW"
            permitted_use = "Historical asset exposure analysis"
            restriction = (
                "Review category definitions, prevalence and "
                "overlapping asset classifications."
            )
            rationale = (
                "Observed variation supports exploratory analysis."
            )

        elif domain == "DISCOVERY":
            decision = "CONDITIONAL_RETROSPECTIVE_ONLY"
            permitted_use = "Historical discovery-method analysis"
            restriction = (
                "Not a pre-incident prediction feature. "
                "Investigate overlapping Unknown classifications."
            )
            rationale = (
                "Describes how historical incidents were discovered."
            )

        elif domain == "IMPACT":
            decision = "CONDITIONAL_RETROSPECTIVE_ONLY"
            permitted_use = "Historical impact analysis"
            restriction = (
                "Potential outcome leakage. Exclude from "
                "pre-incident prediction."
            )
            rationale = (
                "Impact is an observed incident outcome."
            )

        elif domain == "LIFECYCLE":
            decision = "CONDITIONAL_RETROSPECTIVE_ONLY"
            permitted_use = "Historical incident lifecycle analysis"
            restriction = (
                "Interpret alongside numeric duration and unit. "
                "Do not treat Unknown or NA as measurable durations."
            )
            rationale = (
                "Lifecycle unit indicator; not independently "
                "a numeric duration."
            )

    else:
        if domain == "ACTION":
            decision = "SEPARATE_TEXT_REVIEW"
            permitted_use = "Potential narrative or technical NLP"
            restriction = (
                "Requires text quality, privacy and leakage review."
            )
            rationale = (
                "Free-text technical notes require separate assessment."
            )

        elif domain == "IMPACT":
            decision = "CONDITIONAL_RETROSPECTIVE_ONLY"
            permitted_use = "Historical impact analysis"
            restriction = (
                "Potential outcome leakage; inspect currency, "
                "coverage and reporting bias."
            )
            rationale = (
                "Numeric or narrative impact evidence."
            )

        elif domain == "LIFECYCLE":
            decision = "CONDITIONAL_RETROSPECTIVE_ONLY"
            permitted_use = "Historical duration analysis"
            restriction = (
                "Retain original units; validate positive values "
                "and unit semantics before conversion."
            )
            rationale = (
                "Numeric lifecycle duration with incomplete coverage."
            )

        elif domain == "ASSET":
            decision = "CONDITIONAL_REVIEW"
            permitted_use = "Historical asset quantity analysis"
            restriction = (
                "Check measurement meaning, reporting coverage "
                "and extreme values."
            )
            rationale = (
                "Numeric asset amount requires semantic validation."
            )

        else:
            decision = "SEPARATE_REVIEW"
            permitted_use = "Further source investigation"
            restriction = "No model approval."
            rationale = "Field requires additional interpretation."

    if field in [
        "discovery_method.Unknown",
        "discovery_method.unknown",
    ]:
        decision = "REVIEW_TAXONOMY_OVERLAP"
        restriction = (
            "Do not use both as independent features. "
            "Investigate source taxonomy before canonical selection."
        )
        rationale = (
            "The two fields overlap in 4,921 records; "
            "capitalised field has only 13 additional positive records."
        )

    rows.append({
        "field_name": field,
        "domain": domain,
        "data_type": dtype,
        "record_count": int(record["record_count"]),
        "non_missing_count": non_missing,
        "missing_count": int(record["missing_count"]),
        "completeness_pct": completeness,
        "distinct_values": distinct,
        "positive_count": (
            int(true_count) if pd.notna(record["true_count"]) else None
        ),
        "positive_prevalence_pct": prevalence,
        "suitability_decision": decision,
        "permitted_analytical_use": permitted_use,
        "governance_restriction": restriction,
        "assessment_rationale": rationale,
        "model_training_approval": "NOT_APPROVED",
    })

register = pd.DataFrame(rows)

register.to_csv(OUTPUT, index=False)

print("IRON SHIELD | FEATURE SUITABILITY REGISTER")
print("=" * 75)
print(f"Profile fields assessed: {len(profile):,}")
print(f"Register fields generated: {len(register):,}")

print("\nSUITABILITY DECISION DISTRIBUTION")
print("-" * 75)

print(
    register["suitability_decision"]
    .value_counts()
    .to_string()
)

print("\nDOMAIN DISTRIBUTION")
print("-" * 75)

print(
    pd.crosstab(
        register["domain"],
        register["suitability_decision"]
    ).to_string()
)

print("\nMODEL TRAINING APPROVAL")
print("-" * 75)
print(
    register["model_training_approval"]
    .value_counts()
    .to_string()
)

print("\nOUTPUT")
print(OUTPUT.relative_to(ROOT))

print("\nFEATURE SUITABILITY REGISTER GENERATED SUCCESSFULLY")
