from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

SUITABILITY_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_suitability_register.csv"
)

FEATURE_FILE = (
    ROOT / "governance"
    / "iron_shield_feature_register.csv"
)

OUTPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_objective_feature_specification.csv"
)

suitability = pd.read_csv(SUITABILITY_FILE, low_memory=False)
features = pd.read_csv(FEATURE_FILE, low_memory=False)

suitability = suitability.set_index("field_name", drop=False)
features = features.set_index("field_name", drop=False)

# Derived analytical fields are included explicitly.
derived_fields = {
    "incident_date": "TEMPORAL",
    "incident_year": "TEMPORAL",
    "incident_month": "TEMPORAL",
    "incident_quarter": "TEMPORAL",
    "incident_day_of_week": "TEMPORAL",
    "jurisdiction": "ANALYTICAL_DIMENSION",
    "victim.industry.name": "ANALYTICAL_DIMENSION",
}

all_fields = sorted(
    set(suitability.index)
    | set(features.index)
    | set(derived_fields)
)

objectives = {
    "OBJ-01": "Historical Incident Pattern Discovery",
    "OBJ-02": "Unusual Incident Profile Detection",
    "OBJ-05": "Historical Incident Trend Analysis",
}

rows = []


def get_metadata(field):
    suitability_row = (
        suitability.loc[field]
        if field in suitability.index
        else None
    )

    feature_row = (
        features.loc[field]
        if field in features.index
        else None
    )

    if suitability_row is not None:
        domain = suitability_row["domain"]
        suitability_decision = suitability_row["suitability_decision"]
        prevalence = suitability_row["positive_prevalence_pct"]
        restriction = suitability_row["governance_restriction"]
    else:
        domain = derived_fields.get(field, "CORE_FEATURE")
        suitability_decision = "NOT_IN_SOURCE_FIELD_PROFILE"
        prevalence = None
        restriction = "Derived or normalized analytical field."

    if feature_row is not None:
        feature_class = feature_row["feature_class"]
        feature_role = feature_row["analytical_role"]
    else:
        feature_class = derived_fields.get(field, "DERIVED_FEATURE")
        feature_role = "Derived analytical feature"

    return {
        "domain": domain,
        "suitability_decision": suitability_decision,
        "prevalence": prevalence,
        "restriction": restriction,
        "feature_class": feature_class,
        "feature_role": feature_role,
    }


def decide(field, objective, meta):
    domain = meta["domain"]
    suitability_decision = meta["suitability_decision"]
    prevalence = meta["prevalence"]

    # OBJ-01: retrospective clustering
    if objective == "OBJ-01":

        if field in ["jurisdiction", "victim.industry.name"]:
            return (
                "CONDITIONAL_CORE_CANDIDATE",
                "Core descriptive dimensions for historical incident grouping.",
                "Review category quality, Unknown values, reporting bias and encoding."
            )

        if field in ["incident_year", "incident_quarter"]:
            return (
                "OPTIONAL_SENSITIVITY_ONLY",
                "May help examine whether clusters reflect historical reporting periods.",
                "Do not use as default inputs. Compare cluster results with and without time."
            )

        if domain in ["ACTION", "ASSET"] and (
            suitability_decision == "CANDIDATE_EXPLORATORY_REVIEW"
        ):
            try:
                prevalence_value = float(prevalence)
            except (TypeError, ValueError):
                prevalence_value = None

            if prevalence_value is not None and prevalence_value < 1.0:
                return (
                    "DEFER_LOW_PREVALENCE",
                    "Candidate category has less than 1% observed prevalence.",
                    "Review rare-category grouping, stability and distance-metric sensitivity before use."
                )

            return (
                "CONDITIONAL_FEATURE_REVIEW",
                "Potential retrospective incident characteristic.",
                "Review taxonomy, correlated indicators, category dependencies and encoding. No automatic approval."
            )

        return excluded_decision(field, meta)

    # OBJ-02: retrospective anomaly detection
    if objective == "OBJ-02":

        if field in ["jurisdiction", "victim.industry.name"]:
            return (
                "CONDITIONAL_CORE_CANDIDATE",
                "Core dimensions for comparing historical incident profiles.",
                "Test encoding and scaling choices. Assess whether anomalies reflect reporting concentration."
            )

        if field in ["incident_year", "incident_quarter"]:
            return (
                "OPTIONAL_SENSITIVITY_ONLY",
                "May reveal time-related reporting differences.",
                "Exclude from default anomaly inputs. Test separately to avoid time dominating anomaly scores."
            )

        if domain in ["ACTION", "ASSET"] and (
            suitability_decision == "CANDIDATE_EXPLORATORY_REVIEW"
        ):
            try:
                prevalence_value = float(prevalence)
            except (TypeError, ValueError):
                prevalence_value = None

            if prevalence_value is not None and prevalence_value < 1.0:
                return (
                    "DEFER_LOW_PREVALENCE",
                    "Rare category may dominate anomaly detection without representing meaningful unusualness.",
                    "Review rare-category handling, contamination assumptions and false-positive burden."
                )

            return (
                "CONDITIONAL_FEATURE_REVIEW",
                "Potential historical incident profile characteristic.",
                "Test scaling, category dependencies and score stability. Human review is mandatory."
            )

        return excluded_decision(field, meta)

    # OBJ-05: descriptive historical trends
    if objective == "OBJ-05":

        if field in [
            "incident_year",
            "incident_quarter",
            "incident_month",
            "jurisdiction",
        ]:
            return (
                "DESCRIPTIVE_PRIMARY_DIMENSION",
                "Required for historical incident count aggregation.",
                "Measure date completeness and jurisdiction coverage. Preserve Unassigned records."
            )

        if field == "incident_date":
            return (
                "DESCRIPTIVE_DATE_SOURCE",
                "Source date for deriving historical time periods.",
                "Exclude missing or invalid dates from dated aggregates. Never impute dates."
            )

        if field == "incident_day_of_week":
            return (
                "OPTIONAL_DESCRIPTIVE_BREAKDOWN",
                "May support supplementary historical reporting patterns.",
                "Use only records with valid dates. Do not interpret as predictive evidence."
            )

        if field == "victim.industry.name":
            return (
                "OPTIONAL_DESCRIPTIVE_STRATIFIER",
                "May support sector-level breakdowns of recorded incident counts.",
                "Preserve Unknown and disclose reporting coverage limitations."
            )

        return (
            "EXCLUDE_FROM_INITIAL_TREND_ANALYSIS",
            "Not required for the initial time and jurisdiction count analysis.",
            "May be considered in a separately documented descriptive extension."
        )

    raise ValueError(f"Unknown objective: {objective}")


def excluded_decision(field, meta):
    decision = meta["suitability_decision"]
    domain = meta["domain"]
    feature_class = meta["feature_class"]

    if decision == "EXCLUDE_CONSTANT_IN_CURRENT_SNAPSHOT":
        return (
            "EXCLUDE_CONSTANT",
            "No observed variation in the current source snapshot.",
            "Retain for data-quality documentation. Reassess only if the source snapshot changes."
        )

    if decision == "CONDITIONAL_RETROSPECTIVE_ONLY":
        return (
            "EXCLUDE_RETROSPECTIVE_ONLY",
            "Field describes discovery, impact or incident lifecycle information.",
            "Not approved for the initial clustering or anomaly feature set."
        )

    if decision == "REVIEW_TAXONOMY_OVERLAP":
        return (
            "DEFER_TAXONOMY_REVIEW",
            "Potential overlapping or duplicate taxonomy representation.",
            "Resolve source taxonomy before considering analytical use."
        )

    if decision == "SEPARATE_TEXT_REVIEW":
        return (
            "DEFER_TEXT_REVIEW",
            "Free-text field requires separate review.",
            "Assess privacy, text quality, leakage and preprocessing before any NLP use."
        )

    if decision == "CONDITIONAL_REVIEW":
        return (
            "DEFER_SEMANTIC_REVIEW",
            "Meaning and measurement suitability require additional assessment.",
            "Do not use until semantic meaning, coverage and data quality are established."
        )

    if feature_class in [
        "TRACEABILITY",
        "SOURCE_METADATA",
        "TARGET_OR_OUTCOME",
        "DATA_QUALITY",
    ]:
        return (
            "PROHIBITED_MODEL_INPUT",
            "Identifier, metadata, outcome or data-quality field.",
            "Retain for traceability, target definition or quality monitoring only."
        )

    return (
        "EXCLUDE_NOT_APPROVED",
        "Field is not part of the approved initial objective design.",
        "Requires a separate documented justification before reconsideration."
    )


for objective_id, objective_name in objectives.items():
    for field in all_fields:
        meta = get_metadata(field)

        decision, rationale, controls = decide(
            field,
            objective_id,
            meta,
        )

        rows.append({
            "objective_id": objective_id,
            "objective_name": objective_name,
            "field_name": field,
            "domain": meta["domain"],
            "feature_class": meta["feature_class"],
            "analytical_role": meta["feature_role"],
            "source_suitability_decision": meta["suitability_decision"],
            "objective_feature_decision": decision,
            "positive_prevalence_pct": meta["prevalence"],
            "decision_rationale": rationale,
            "required_governance_controls": controls,
            "model_training_approval": "NOT_APPROVED",
        })


result = pd.DataFrame(rows)

result.to_csv(OUTPUT_FILE, index=False)

print("\nIRON SHIELD | OBJECTIVE FEATURE SPECIFICATION")
print("=" * 75)
print(f"Unique fields assessed: {len(all_fields):,}")
print(f"Objectives assessed: {len(objectives)}")
print(f"Specification rows: {len(result):,}")
print(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")

for objective_id in objectives:
    subset = result[result["objective_id"] == objective_id]

    print(f"\n{objective_id} | {objectives[objective_id]}")
    print("-" * 75)
    print(
        subset["objective_feature_decision"]
        .value_counts()
        .to_string()
    )

print("\nMODEL TRAINING APPROVAL")
print(
    result["model_training_approval"]
    .value_counts()
    .to_string()
)

print("\nOBJECTIVE FEATURE SPECIFICATION GENERATED")
