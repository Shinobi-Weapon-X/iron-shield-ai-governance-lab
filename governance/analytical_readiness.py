from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vcdb_normalized.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "governance"
    / "iron_shield_analytical_readiness.csv"
)


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
        dtype={"victim.industry": str},
    )

    total = len(df)

    missing_dates = int(df["incident_date"].isna().sum())
    missing_summaries = int(df["summary"].isna().sum())

    valid_dates = total - missing_dates
    valid_summaries = total - missing_summaries

    status_counts = df["incident_status"].value_counts()

    confirmed = int(status_counts.get("Confirmed", 0))
    suspected = int(status_counts.get("Suspected", 0))
    near_miss = int(status_counts.get("Near miss", 0))
    false_positive = int(status_counts.get("False positive", 0))

    confirmed_pct = (
        confirmed / total * 100 if total else 0
    )

    unknown_industry = int(
        (df["victim.industry.name"] == "Unknown").sum()
    )

    unassigned_jurisdiction = int(
        (df["jurisdiction"] == "Unassigned").sum()
    )

    duplicated_id_records = int(
        df["duplicate_incident_id"].sum()
    )

    assessments = [
        {
            "application": "Descriptive and sector analytics",
            "readiness": "READY_WITH_LIMITATIONS",
            "evidence": (
                f"{total:,} records; "
                f"{df['jurisdiction'].nunique()} jurisdiction groups; "
                f"{df['victim.industry.name'].nunique()} industry categories."
            ),
            "limitations": (
                f"{unassigned_jurisdiction:,} unassigned jurisdiction "
                f"records; {unknown_industry:,} Unknown industry records; "
                "source reporting bias and non-representative coverage."
            ),
            "conditions": (
                "Preserve Unassigned and Unknown categories. "
                "Do not interpret raw counts as national breach rates "
                "or comparative cybersecurity performance."
            ),
        },
        {
            "application": "Temporal trend analysis",
            "readiness": "CONDITIONAL",
            "evidence": (
                f"{valid_dates:,} records with valid incident dates; "
                f"{missing_dates:,} missing dates."
            ),
            "limitations": (
                "Incomplete date coverage; historical records and "
                "uneven reporting periods; latest periods may be incomplete."
            ),
            "conditions": (
                "Disclose date coverage, use valid dates only for "
                "date-based analysis, retain missing dates separately, "
                "and assess reporting-period completeness."
            ),
        },
        {
            "application": "Supervised incident status classification",
            "readiness": "NOT_READY",
            "evidence": (
                f"Confirmed: {confirmed:,}; "
                f"Suspected: {suspected:,}; "
                f"Near miss: {near_miss:,}; "
                f"False positive: {false_positive:,}; "
                f"Confirmed share: {confirmed_pct:.2f}%."
            ),
            "limitations": (
                "Extreme class imbalance; only nine Near miss records "
                "and no False positive records. Source status is not "
                "a legal breach determination."
            ),
            "conditions": (
                "Do not train or claim reliable multiclass status "
                "prediction using this target at present. Define and "
                "validate an alternative target before reconsideration. "
                "Prevent status-field target leakage."
            ),
        },
        {
            "application": "Anomaly detection",
            "readiness": "CONDITIONAL",
            "evidence": (
                f"{total:,} records available for exploratory "
                "unsupervised analysis."
            ),
            "limitations": (
                "No validated anomaly ground truth; reporting bias, "
                "duplicate identifiers and historical heterogeneity."
            ),
            "conditions": (
                "Define an explicit feature set, investigate duplicates, "
                "test algorithm stability and treat anomaly scores as "
                "investigation signals, not proof of malicious activity."
            ),
        },
        {
            "application": "Incident clustering",
            "readiness": "CONDITIONAL",
            "evidence": (
                f"{df['victim.industry.name'].nunique()} industry "
                f"categories and {df['jurisdiction'].nunique()} "
                "jurisdiction groups available."
            ),
            "limitations": (
                "Mixed feature types, uneven class representation, "
                "incomplete dates and source-reporting bias."
            ),
            "conditions": (
                "Document feature encoding and scaling, test cluster "
                "stability, evaluate interpretability and avoid treating "
                "clusters as verified threat groups."
            ),
        },
        {
            "application": "Natural language processing",
            "readiness": "CONDITIONAL",
            "evidence": (
                f"{valid_summaries:,} records with summaries; "
                f"{missing_summaries:,} missing summaries."
            ),
            "limitations": (
                "Variable narrative detail, possible sensitive information, "
                "historical language variation and possible outcome leakage."
            ),
            "conditions": (
                "Assess text quality and privacy, document preprocessing, "
                "remove inappropriate identifiers and test for target "
                "leakage before model development."
            ),
        },
    ]

    result = pd.DataFrame(assessments)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nIRON SHIELD | ANALYTICAL READINESS ASSESSMENT")
    print("=" * 70)
    print(f"Dataset records: {total:,}")
    print(f"Valid incident dates: {valid_dates:,}")
    print(f"Missing incident dates: {missing_dates:,}")
    print(f"Available summaries: {valid_summaries:,}")
    print(f"Missing summaries: {missing_summaries:,}")
    print(f"Confirmed status share: {confirmed_pct:.2f}%")
    print(f"Duplicated incident ID records: {duplicated_id_records:,}")

    print("\nAPPLICATION READINESS")
    print("-" * 70)

    for _, row in result.iterrows():
        print(f"\n{row['application']}")
        print(f"Readiness: {row['readiness']}")
        print(f"Evidence: {row['evidence']}")

    print("\nREADINESS DISTRIBUTION")
    print("-" * 70)
    print(result["readiness"].value_counts().to_string())

    print("\nOUTPUT")
    print("-" * 70)
    print(OUTPUT_FILE.relative_to(PROJECT_ROOT))
    print("\nANALYTICAL READINESS ASSESSMENT GENERATED")


if __name__ == "__main__":
    main()
