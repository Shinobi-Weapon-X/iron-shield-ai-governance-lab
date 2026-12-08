from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "iron_shield_analytical_dataset.csv"
)

PROFILE_OUTPUT = (
    ROOT / "governance"
    / "iron_shield_feature_candidate_profile.csv"
)

DEPENDENCY_OUTPUT = (
    ROOT / "governance"
    / "iron_shield_industry_code_dependency_audit.csv"
)


def main():
    if not INPUT_FILE.exists():
        raise SystemExit(f"Missing analytical dataset: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    fields = [
        "jurisdiction",
        "victim.industry.name",
    ]

    missing_fields = [
        field for field in fields
        if field not in df.columns
    ]

    if missing_fields:
        raise SystemExit(f"Missing fields: {missing_fields}")

    profile_rows = []

    for field in fields:
        values = df[field].astype("string").str.strip()
        missing = values.isna() | values.eq("")
        counts = values[~missing].value_counts()

        for category, count in counts.items():
            profile_rows.append({
                "field_name": field,
                "category": str(category),
                "record_count": int(count),
                "percentage_of_all_records": round(
                    count / len(df) * 100, 2
                ),
                "missing_records": int(missing.sum()),
                "total_records": len(df),
                "distinct_non_missing_values": int(
                    values[~missing].nunique()
                ),
            })

    profile = pd.DataFrame(profile_rows)
    profile.to_csv(PROFILE_OUTPUT, index=False)

    category_field = "victim.industry.name"
    code_field = "victim.industry"

    for field in [category_field, code_field]:
        if field not in df.columns:
            raise SystemExit(f"Missing dependency field: {field}")

    paired = df[[category_field, code_field]].copy()

    for field in [category_field, code_field]:
        paired[field] = (
            paired[field]
            .astype("string")
            .str.strip()
        )

    valid = paired[
        paired[category_field].notna()
        & paired[code_field].notna()
        & paired[category_field].ne("")
        & paired[code_field].ne("")
    ].copy()

    mapping = (
        valid.groupby(code_field)[category_field]
        .nunique()
    )

    codes_per_category = (
        valid.groupby(category_field)[code_field]
        .nunique()
    )

    dependency_rows = []

    for category, code_count in codes_per_category.items():
        category_records = valid[
            valid[category_field] == category
        ]

        dependency_rows.append({
            "audit_level": "CATEGORY",
            "category": str(category),
            "detailed_code": "",
            "record_count": len(category_records),
            "distinct_detailed_codes": int(code_count),
            "mapped_category_count": "",
            "mapping_status": "CATEGORY_PROFILE",
        })

    code_counts = valid[code_field].value_counts()

    for code, record_count in code_counts.items():
        category_count = int(mapping.loc[code])

        mapped_categories = sorted(
            valid.loc[
                valid[code_field] == code,
                category_field
            ].dropna().unique().tolist()
        )

        dependency_rows.append({
            "audit_level": "CODE",
            "category": "|".join(mapped_categories),
            "detailed_code": str(code),
            "record_count": int(record_count),
            "distinct_detailed_codes": 1,
            "mapped_category_count": category_count,
            "mapping_status": (
                "ONE_CATEGORY"
                if category_count == 1
                else "MULTIPLE_CATEGORIES"
            ),
        })

    dependency = pd.DataFrame(dependency_rows)
    dependency.to_csv(DEPENDENCY_OUTPUT, index=False)

    print("\nIRON SHIELD | FEATURE CANDIDATE EVIDENCE")
    print("=" * 75)
    print(f"Dataset records: {len(df):,}")
    print(f"Profile rows: {len(profile):,}")
    print(f"Valid industry pairs: {len(valid):,}")
    print(f"Distinct detailed codes: {len(mapping):,}")
    print(
        "Codes mapped to multiple categories:",
        int((mapping > 1).sum())
    )

    print("\nOUTPUT FILES")
    print("-" * 75)
    print(PROFILE_OUTPUT.relative_to(ROOT))
    print(DEPENDENCY_OUTPUT.relative_to(ROOT))

    print("\nFEATURE PROFILE SUMMARY")
    print("-" * 75)

    for field in fields:
        values = df[field].astype("string").str.strip()
        print(
            f"{field}: "
            f"{values[~(values.isna() | values.eq(''))].nunique()} "
            "distinct values"
        )

    print("\nEVIDENCE AUDIT COMPLETE")


if __name__ == "__main__":
    main()
