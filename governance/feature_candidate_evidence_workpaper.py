from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = (
    ROOT / "governance"
    / "iron_shield_feature_candidate_evidence_workpaper.csv"
)

PROFILE_REF = (
    "governance/iron_shield_feature_candidate_profile.csv"
)

DEPENDENCY_REF = (
    "governance/iron_shield_industry_code_dependency_audit.csv"
)

OBJECTIVES = {
    "OBJ-01": "Historical Incident Pattern Discovery",
    "OBJ-02": "Unusual Incident Profile Detection",
}

FEATURES = {
    "jurisdiction": {
        "business_relevance": (
            "Jurisdiction may provide geographic context for historical "
            "incident grouping and profile comparison. Its usefulness "
            "remains conditional on the analytical purpose and source "
            "reporting characteristics."
        ),
        "data_quality": (
            "11,730 records; six distinct values; zero blank or null "
            "values in the normalized analytical field. The explicit "
            "Unassigned category contains 1,916 records (16.33%)."
        ),
        "representation": (
            "United States accounts for 8,473 records (72.23%). "
            "Unassigned accounts for 1,916 (16.33%). United Kingdom "
            "accounts for 632 (5.39%), European Union 464 (3.96%), "
            "Australia 209 (1.78%), and Singapore 36 (0.31%). "
            "The largest category represents 72.23%; the top three "
            "categories represent 93.96% of all records."
        ),
        "bias_and_representativeness": (
            "The dataset is a collection of publicly reported incidents "
            "and is not a representative sample of global cyber incidents. "
            "The United States concentration and Unassigned records may "
            "reflect source coverage, reporting practices and dataset "
            "construction rather than underlying incident prevalence. "
            "The small Singapore sample may be underrepresented."
        ),
        "feature_dependencies": (
            "The profile artifact establishes the observed jurisdiction "
            "distribution. Dependencies with other geographic, source or "
            "organizational fields have not yet been assessed."
        ),
        "leakage_and_temporal_validity": (
            "The field describes historical incident jurisdiction. "
            "The available evidence does not establish when this value "
            "became available relative to an incident or a hypothetical "
            "decision point. Predictive-time availability remains "
            "unverified."
        ),
    },
    "victim.industry.name": {
        "business_relevance": (
            "Broad victim industry may support sector-based historical "
            "incident grouping and comparison. It is a contextual "
            "dimension, not evidence that an industry caused an incident."
        ),
        "data_quality": (
            "11,730 records; 21 distinct categories; zero blank or null "
            "values in the normalized analytical field. The explicit "
            "Unknown category contains 232 records (1.98%)."
        ),
        "representation": (
            "Healthcare accounts for 2,852 records (24.31%) and Public "
            "for 2,548 (21.72%). The top three categories account for "
            "56.13%; the top five account for 74.37%. Agriculture has "
            "seven records and Management has fifteen, indicating a "
            "long tail of low-frequency categories."
        ),
        "bias_and_representativeness": (
            "The observed sector distribution reflects the composition "
            "and reporting coverage of the public incident dataset. "
            "It should not be interpreted as the relative cyber risk "
            "or breach incidence of each industry. Small categories "
            "may be unstable in clustering or anomaly analysis."
        ),
        "feature_dependencies": (
            "All 11,730 records have paired broad industry and detailed "
            "industry-code values. The 927 distinct detailed codes each "
            "map to exactly one broad category in this dataset. The "
            "detailed code is a higher-granularity representation and "
            "should be assessed separately rather than combined by "
            "default. The Unknown category contains six detailed codes; "
            "224 of its 232 records use code 000."
        ),
        "leakage_and_temporal_validity": (
            "The field describes the victim industry associated with a "
            "historical incident. The available evidence does not establish "
            "whether the industry value was recorded or available before "
            "the incident or at a hypothetical decision point. "
            "Predictive-time availability remains unverified."
        ),
    },
}

DIMENSIONS = [
    "business_relevance",
    "data_quality",
    "representation",
    "bias_and_representativeness",
    "feature_dependencies",
    "leakage_and_temporal_validity",
]


def main():
    profile_path = ROOT / PROFILE_REF
    dependency_path = ROOT / DEPENDENCY_REF

    for path in [profile_path, dependency_path]:
        if not path.exists():
            raise SystemExit(f"Missing evidence artifact: {path}")

    profile = pd.read_csv(profile_path)

    if len(profile) != 27:
        raise SystemExit(
            f"Unexpected profile row count: {len(profile)}"
        )

    dependency = pd.read_csv(dependency_path)
    code_rows = dependency[
        dependency["audit_level"].eq("CODE")
    ]

    if len(code_rows) != 927:
        raise SystemExit(
            f"Unexpected industry code count: {len(code_rows)}"
        )

    if not code_rows["mapping_status"].eq("ONE_CATEGORY").all():
        raise SystemExit(
            "Industry dependency audit contains unexpected mappings"
        )

    rows = []

    for objective_id, objective_name in OBJECTIVES.items():
        for field_name, findings in FEATURES.items():
            for dimension in DIMENSIONS:
                evidence_refs = [PROFILE_REF]

                if (
                    field_name == "victim.industry.name"
                    and dimension == "feature_dependencies"
                ):
                    evidence_refs.append(DEPENDENCY_REF)

                if (
                    field_name == "jurisdiction"
                    and dimension == "feature_dependencies"
                ):
                    evidence_note = (
                        "No dependency audit has yet been completed "
                        "for this dimension."
                    )
                else:
                    evidence_note = (
                        "Observed finding recorded for further "
                        "independent review."
                    )

                rows.append({
                    "objective_id": objective_id,
                    "objective_name": objective_name,
                    "field_name": field_name,
                    "evidence_dimension": dimension,
                    "evidence_findings": findings[dimension],
                    "evidence_references": " | ".join(evidence_refs),
                    "evidence_limitation": evidence_note,
                    "evidence_collection_status": (
                        "COLLECTED_PENDING_REVIEW"
                    ),
                    "review_outcome": "PENDING",
                    "model_training_approval": "NOT_APPROVED",
                })

    workpaper = pd.DataFrame(rows)

    if len(workpaper) != 24:
        raise SystemExit(
            f"Expected 24 evidence entries, got {len(workpaper)}"
        )

    if workpaper.duplicated(
        subset=[
            "objective_id",
            "field_name",
            "evidence_dimension",
        ]
    ).any():
        raise SystemExit("Duplicate evidence entries detected")

    workpaper.to_csv(OUTPUT, index=False)

    print("\nIRON SHIELD | FEATURE CANDIDATE EVIDENCE WORKPAPER")
    print("=" * 75)
    print(f"Evidence entries: {len(workpaper)}")
    print(f"Objectives: {workpaper['objective_id'].nunique()}")
    print(f"Features: {workpaper['field_name'].nunique()}")
    print(f"Evidence dimensions: {len(DIMENSIONS)}")
    print(
        "Collection statuses:",
        workpaper["evidence_collection_status"].value_counts().to_dict()
    )
    print(
        "Review outcomes:",
        workpaper["review_outcome"].value_counts().to_dict()
    )
    print(
        "Training approvals:",
        workpaper["model_training_approval"].value_counts().to_dict()
    )
    print(f"\nCreated: {OUTPUT.relative_to(ROOT)}")
    print("\nFORMAL REVIEW REGISTER: NOT MODIFIED")
    print("EVIDENCE WORKPAPER CREATION COMPLETE")


if __name__ == "__main__":
    main()
