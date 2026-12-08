from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "vcdb"

OUTPUT = (
    ROOT
    / "governance"
    / "iron_shield_source_field_profile.csv"
)

raw_files = list(RAW_DIR.rglob("*.csv"))

if not raw_files:
    raise FileNotFoundError("Original VCDB CSV not found.")

raw_file = max(raw_files, key=lambda path: path.stat().st_size)

headers = pd.read_csv(
    raw_file,
    nrows=0,
    low_memory=False
).columns.tolist()

prefixes = {
    "ACTION": ("action.",),
    "ASSET": (
        "asset.variety.",
        "asset.hosting.",
        "asset.management.",
        "asset.ownership.",
        "asset.role.",
        "asset.total_amount",
    ),
    "DISCOVERY": ("discovery_method.",),
    "IMPACT": (
        "impact.loss.",
        "impact.overall_",
        "impact.notes",
    ),
    "LIFECYCLE": (
        "timeline.compromise.",
        "timeline.discovery.",
        "timeline.exfiltration.",
        "timeline.containment.",
    ),
}

selected = []

for group_prefixes in prefixes.values():
    for field in headers:
        if any(field.startswith(p) for p in group_prefixes):
            if field not in selected:
                selected.append(field)

if not selected:
    raise ValueError("No candidate fields were found.")

print("IRON SHIELD | SOURCE FIELD EVIDENCE PROFILE")
print("=" * 75)
print(f"Source records expected: 11,730")
print(f"Candidate fields selected: {len(selected)}")

df = pd.read_csv(
    raw_file,
    usecols=selected,
    low_memory=False
)

print(f"Source records loaded: {len(df):,}")

rows = []

for field in selected:
    series = df[field]
    non_missing = series.notna().sum()

    if field.startswith("action."):
        domain = "ACTION"
    elif field.startswith("asset."):
        domain = "ASSET"
    elif field.startswith("discovery_method."):
        domain = "DISCOVERY"
    elif field.startswith("impact."):
        domain = "IMPACT"
    else:
        domain = "LIFECYCLE"

    true_count = None

    if pd.api.types.is_bool_dtype(series):
        true_count = int(series.fillna(False).sum())

    elif series.dropna().astype(str).str.lower().isin(
        ["true", "false"]
    ).all() and non_missing:
        true_count = int(
            series.astype(str).str.lower().eq("true").sum()
        )

    rows.append({
        "field_name": field,
        "domain": domain,
        "data_type": str(series.dtype),
        "record_count": len(df),
        "non_missing_count": int(non_missing),
        "missing_count": int(series.isna().sum()),
        "completeness_pct": round(
            non_missing / len(df) * 100, 2
        ),
        "distinct_values": int(series.nunique(dropna=True)),
        "true_count": true_count,
    })

profile = pd.DataFrame(rows)

profile = profile.sort_values(
    ["domain", "completeness_pct", "field_name"],
    ascending=[True, False, True]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
profile.to_csv(OUTPUT, index=False)

print("\nDOMAIN SUMMARY")
print("-" * 75)

summary = (
    profile.groupby("domain")
    .agg(
        fields=("field_name", "count"),
        populated_fields=(
            "non_missing_count",
            lambda values: int((values > 0).sum())
        ),
        average_completeness=("completeness_pct", "mean"),
    )
)

print(summary.round(2).to_string())

print("\nTOP POPULATED FIELDS BY DOMAIN")
print("-" * 75)

for domain in prefixes:
    subset = profile[
        profile["domain"] == domain
    ].sort_values(
        "completeness_pct",
        ascending=False
    ).head(12)

    print(f"\n{domain}")

    if subset.empty:
        print("No matching fields.")
        continue

    print(
        subset[
            [
                "field_name",
                "non_missing_count",
                "completeness_pct",
                "distinct_values",
                "true_count",
            ]
        ].to_string(index=False)
    )

print("\nOUTPUT")
print(OUTPUT.relative_to(ROOT))

print("\nSOURCE FIELD PROFILE GENERATED SUCCESSFULLY")
