from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "vcdb"

raw_files = list(RAW_DIR.rglob("*.csv"))

if not raw_files:
    raise FileNotFoundError("Original VCDB CSV not found.")

RAW_FILE = max(raw_files, key=lambda path: path.stat().st_size)

fields = [
    "discovery_method.Unknown",
    "discovery_method.unknown",
    "discovery_method.External",
    "discovery_method.Internal",
    "timeline.discovery.value",
    "timeline.discovery.unit.Days",
    "timeline.discovery.unit.Hours",
    "timeline.discovery.unit.Minutes",
    "timeline.discovery.unit.Months",
    "timeline.discovery.unit.Weeks",
    "timeline.discovery.unit.Years",
    "timeline.discovery.unit.Unknown",
    "timeline.discovery.unit.NA",
    "timeline.containment.value",
    "timeline.containment.unit.Days",
    "timeline.containment.unit.Hours",
    "timeline.containment.unit.Minutes",
    "timeline.containment.unit.Months",
    "timeline.containment.unit.Weeks",
    "timeline.containment.unit.Years",
    "timeline.containment.unit.Unknown",
    "timeline.containment.unit.NA",
]

headers = pd.read_csv(
    RAW_FILE,
    nrows=0,
    low_memory=False
).columns.tolist()

available = [field for field in fields if field in headers]
missing = [field for field in fields if field not in headers]

df = pd.read_csv(
    RAW_FILE,
    usecols=available,
    low_memory=False
)

print("IRON SHIELD | SOURCE FIELD RELATIONSHIP AUDIT")
print("=" * 75)
print(f"Records inspected: {len(df):,}")
print(f"Fields inspected: {len(available)}")
print(f"Requested fields unavailable: {len(missing)}")

if missing:
    print("\nUNAVAILABLE FIELDS")
    for field in missing:
        print(field)

print("\nDISCOVERY CLASSIFICATION RELATIONSHIP")
print("-" * 75)

discovery_fields = [
    field for field in [
        "discovery_method.Unknown",
        "discovery_method.unknown",
        "discovery_method.External",
        "discovery_method.Internal",
    ]
    if field in df.columns
]

for field in discovery_fields:
    values = df[field].fillna(False).astype(bool)
    print(f"{field}: {int(values.sum()):,} positive records")

if (
    "discovery_method.Unknown" in df.columns
    and "discovery_method.unknown" in df.columns
):
    upper = df["discovery_method.Unknown"].fillna(False).astype(bool)
    lower = df["discovery_method.unknown"].fillna(False).astype(bool)

    print("\nCapitalisation comparison")
    print(f"Both true: {(upper & lower).sum():,}")
    print(f"Uppercase only: {(upper & ~lower).sum():,}")
    print(f"Lowercase only: {(lower & ~upper).sum():,}")
    print(f"Neither true: {(~upper & ~lower).sum():,}")

print("\nLIFECYCLE VALUE AND UNIT RELATIONSHIPS")
print("-" * 75)

for stage in ["discovery", "containment"]:
    value_field = f"timeline.{stage}.value"

    if value_field not in df.columns:
        continue

    values = pd.to_numeric(df[value_field], errors="coerce")
    populated = values.notna()

    print(f"\n{stage.upper()}")
    print(f"Numeric values populated: {populated.sum():,}")
    print(f"Zero or negative values: {(values[populated] <= 0).sum():,}")
    print(f"Distinct numeric values: {values.nunique(dropna=True)}")

    unit_fields = [
        field for field in df.columns
        if field.startswith(f"timeline.{stage}.unit.")
    ]

    unit_counts = []

    for field in unit_fields:
        count = int(
            df[field].fillna(False).astype(bool).sum()
        )

        if count:
            unit_counts.append((field, count))

    print("Positive unit indicators:")

    for field, count in sorted(
        unit_counts,
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"  {field}: {count:,}")

    if unit_fields:
        unit_matrix = df[unit_fields].fillna(False).astype(bool)
        unit_total = unit_matrix.sum(axis=1)

        print(
            "Records with multiple positive unit indicators: "
            f"{(unit_total > 1).sum():,}"
        )

        print(
            "Records with populated value but no positive unit: "
            f"{(populated & (unit_total == 0)).sum():,}"
        )

        print(
            "Records with positive unit but missing value: "
            f"((unit_total > 0) & ~populated).sum(): "
            f"{((unit_total > 0) & ~populated).sum():,}"
        )

print("\nSOURCE FIELD RELATIONSHIP AUDIT COMPLETED")
