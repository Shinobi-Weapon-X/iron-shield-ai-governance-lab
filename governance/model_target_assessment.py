from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

SOURCE_FILE = (
    ROOT / "data" / "processed" / "vcdb_normalized.csv"
)

ANALYTICAL_FILE = (
    ROOT / "data" / "processed"
    / "iron_shield_analytical_dataset.csv"
)

OUTPUT_FILE = (
    ROOT / "governance"
    / "iron_shield_model_target_assessment.csv"
)


def build_status_profile(source):
    counts = source["incident_status"].value_counts(
        dropna=False
    )

    total = len(source)

    return "; ".join(
        f"{label}: {count:,} ({count / total:.2%})"
        for label, count in counts.items()
    )


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    if not ANALYTICAL_FILE.exists():
        raise FileNotFoundError(ANALYTICAL_FILE)

    source = pd.read_csv(
        SOURCE_FILE,
        low_memory=False
    )

    analytical = pd.read_csv(
        ANALYTICAL_FILE,
        low_memory=False
    )

    required_status_fields = ["incident_status"]

    missing = [
        field for field in required_status_fields
        if field not in source.columns
    ]

    if missing:
        raise ValueError(
            f"Missing source fields: {missing}"
        )

    total_records = len(source)

    valid_dates = int(
        analytical["incident_date"].notna().sum()
    )

    missing_dates = total_records - valid_dates

    confirmed = int(
        (source["incident_status"] == "Confirmed").sum()
    )

    confirmed_share = confirmed / total_records

    status_profile = build_status_profile(source)

    objectives = [
        {
            "objective_id": "OBJ-01",
            "objective_name": "Historical Incident Pattern Discovery",
            "learning_paradigm": "UNSUPERVISED_CLUSTERING",
            "proposed_target": "NONE - NO LABEL REQUIRED",
            "target_definition": (
                "No supervised target. Group historical incidents "
                "according to similarities in approved incident "
                "characteristics."
            ),
            "prediction_decision_point": (
                "Retrospective analytical exploration. "
                "No future prediction is claimed."
            ),
            "candidate_inputs": (
                "jurisdiction; victim.industry.name; "
                "incident temporal features where appropriate"
            ),
            "excluded_inputs": (
                "source_record_id; source_row_number; incident_id; "
                "incident_status; source metadata; unreviewed narrative"
            ),
            "principal_risks": (
                "Reporting bias; categorical encoding choices; "
                "duplicate incident identifiers; missing dates; "
                "clusters may reflect reporting patterns rather "
                "than genuine threat typologies."
            ),
            "validation_requirements": (
                "Compare alternative cluster counts; assess silhouette "
                "score where appropriate; test cluster stability; "
                "profile clusters; conduct domain review."
            ),
            "current_evidence": (
                f"{total_records:,} historical records; "
                "industry and jurisdiction fields available."
            ),
            "approval_status": "CONDITIONAL_EXPLORATORY_ONLY",
            "approval_conditions": (
                "Approve feature representation; retain traceability; "
                "document missingness and reporting limitations; "
                "do not interpret clusters as future risk scores."
            ),
        },
        {
            "objective_id": "OBJ-02",
            "objective_name": "Unusual Incident Profile Detection",
            "learning_paradigm": "UNSUPERVISED_ANOMALY_DETECTION",
            "proposed_target": "NONE - NO LABEL REQUIRED",
            "target_definition": (
                "No supervised target. Identify records that differ "
                "from learned historical incident profiles."
            ),
            "prediction_decision_point": (
                "Retrospective screening of historical records, "
                "followed by human review."
            ),
            "candidate_inputs": (
                "jurisdiction; victim.industry.name; "
                "approved temporal features"
            ),
            "excluded_inputs": (
                "source_record_id; source_row_number; incident_id; "
                "incident_status; source metadata; unreviewed narrative"
            ),
            "principal_risks": (
                "Rare does not mean malicious; reporting bias; "
                "feature scaling; categorical encoding; "
                "contamination assumptions; missing dates."
            ),
            "validation_requirements": (
                "Review high-scoring records; assess stability; "
                "compare alternative contamination settings; "
                "measure false-positive review burden; "
                "document analyst decisions."
            ),
            "current_evidence": (
                f"{total_records:,} historical records available. "
                "No independently labelled anomaly ground truth."
            ),
            "approval_status": "CONDITIONAL_EXPLORATORY_ONLY",
            "approval_conditions": (
                "Treat anomaly scores as screening signals only. "
                "Require human review. Never equate an anomaly "
                "with malicious activity or confirmed compromise."
            ),
        },
        {
            "objective_id": "OBJ-03",
            "objective_name": "Source-Reported Incident Status Classification",
            "learning_paradigm": "SUPERVISED_CLASSIFICATION",
            "proposed_target": "incident_status",
            "target_definition": (
                "VCDB source-reported categories: Confirmed, "
                "Suspected, Near miss and False positive."
            ),
            "prediction_decision_point": (
                "Not established. The availability of status "
                "information at a genuine prediction point "
                "has not been demonstrated."
            ),
            "candidate_inputs": (
                "No inputs approved. Requires a separate "
                "prediction-time feature review."
            ),
            "excluded_inputs": (
                "incident_status and all component status fields "
                "must not be used as predictors."
            ),
            "principal_risks": (
                f"Severe class imbalance: {confirmed_share:.2%} "
                f"Confirmed. Source-reported status is not a legal "
                "breach determination. Potential target leakage "
                "and weak minority-class representation. "
                f"Observed distribution: {status_profile}"
            ),
            "validation_requirements": (
                "Establish label validity; prediction-time availability; "
                "temporal holdout; class-specific precision and recall; "
                "confusion matrix; calibration and baseline comparison."
            ),
            "current_evidence": (
                f"{total_records:,} records. "
                f"Confirmed: {confirmed:,} ({confirmed_share:.2%}). "
                "False positive: 0 records."
            ),
            "approval_status": "NOT_APPROVED",
            "approval_conditions": (
                "Do not train or present as a validated prediction "
                "model until target validity, label availability, "
                "leakage controls and minority-class feasibility "
                "are demonstrated."
            ),
        },
        {
            "objective_id": "OBJ-04",
            "objective_name": "Future Cyber Breach Probability Prediction",
            "learning_paradigm": "SUPERVISED_BINARY_CLASSIFICATION",
            "proposed_target": (
                "FUTURE_BREACH_EVENT - NOT AVAILABLE"
            ),
            "target_definition": (
                "Would require a defined observation population, "
                "time horizon, positive breach outcomes and "
                "negative non-breach observations."
            ),
            "prediction_decision_point": (
                "Not established. No organisation-level "
                "observation framework or prediction horizon "
                "has been defined."
            ),
            "candidate_inputs": (
                "None approved. Existing incident-only records "
                "do not establish organisation-level exposure."
            ),
            "excluded_inputs": (
                "Historical incident identifiers and post-event "
                "information cannot substitute for pre-event "
                "risk indicators."
            ),
            "principal_risks": (
                "Case-only dataset; absent non-incident population; "
                "unknown reporting coverage; selection bias; "
                "no defensible organisation-level denominator."
            ),
            "validation_requirements": (
                "Obtain a representative observation population; "
                "define exposure and follow-up periods; establish "
                "positive and negative labels; assess sampling "
                "bias and external validity."
            ),
            "current_evidence": (
                "VCDB contains recorded incidents, not a complete "
                "population of organisations with and without breaches."
            ),
            "approval_status": "NOT_APPROVED",
            "approval_conditions": (
                "Requires a fundamentally different data design "
                "and independently validated outcome labels."
            ),
        },
        {
            "objective_id": "OBJ-05",
            "objective_name": "Historical Incident Trend Analysis",
            "learning_paradigm": "DESCRIPTIVE_TEMPORAL_ANALYSIS",
            "proposed_target": (
                "AGGREGATED_INCIDENT_COUNTS_BY_TIME_PERIOD"
            ),
            "target_definition": (
                "Historical counts of recorded incidents aggregated "
                "by an explicitly defined time period."
            ),
            "prediction_decision_point": (
                "Descriptive retrospective analysis only. "
                "Forecasting is not currently approved."
            ),
            "candidate_inputs": (
                "incident_date; incident_year; incident_month; "
                "incident_quarter; jurisdiction"
            ),
            "excluded_inputs": (
                "Missing or invalid dates from temporal aggregation; "
                "traceability identifiers as analytical predictors."
            ),
            "principal_risks": (
                "Substantial date missingness; inconsistent reporting "
                "over time; changing source coverage; counts do not "
                "represent underlying breach incidence."
            ),
            "validation_requirements": (
                "Measure date completeness by period and jurisdiction; "
                "assess source coverage and reporting changes; "
                "document missing-date exclusions."
            ),
            "current_evidence": (
                f"Valid incident dates: {valid_dates:,} "
                f"({valid_dates / total_records:.2%}); "
                f"missing dates: {missing_dates:,} "
                f"({missing_dates / total_records:.2%})."
            ),
            "approval_status": "CONDITIONAL_DESCRIPTIVE_ONLY",
            "approval_conditions": (
                "Restrict conclusions to recorded incidents. "
                "No future breach forecasting until temporal "
                "coverage and reporting stability are demonstrated."
            ),
        },
    ]

    assessment = pd.DataFrame(objectives)

    if assessment["objective_id"].duplicated().any():
        raise ValueError("Duplicate objective identifiers found.")

    if assessment.isna().any().any():
        raise ValueError("Assessment contains missing values.")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    assessment.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nIRON SHIELD | MODEL TARGET ASSESSMENT")
    print("=" * 65)

    print(f"Source records: {total_records:,}")
    print(f"Objectives assessed: {len(assessment)}")
    print(f"Valid incident dates: {valid_dates:,}")
    print(f"Missing incident dates: {missing_dates:,}")
    print(f"Confirmed status share: {confirmed_share:.2%}")

    print("\nOBJECTIVE APPROVAL DISTRIBUTION")
    print("-" * 65)

    print(
        assessment["approval_status"]
        .value_counts()
        .to_string()
    )

    print("\nASSESSMENT REGISTER")
    print("-" * 65)

    print(
        assessment[
            [
                "objective_id",
                "objective_name",
                "learning_paradigm",
                "approval_status",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT")
    print(OUTPUT_FILE.relative_to(ROOT))

    print("\nMODEL TARGET ASSESSMENT GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
