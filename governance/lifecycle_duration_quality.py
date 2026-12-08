from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "vcdb"

raw_files = list(RAW_DIR.rglob("*.csv"))

if not raw_files:
    raise FileNotFoundError("Original VCDB CSV not found.")

RAW_FILE = max(raw_files, key=lambda path: path.stat().st_size)

stages = ["discovery", "containment"]

fields = []

for stage in stages:
    fields.append(f"timeline.{stage}.value")

    fields.extend([
        f"timeline.{stage}.unit.{unit}"
        for unit in [
            "Seconds",
            "Minutes",
            "Hours",
            "Days",
            "Weeks",
            "Months",
            "Years",
            "Unknown",
            "NA",
        ]
    ])

headers = pd.read_csv(
    RAW_FILE,
    nrows=0,
    low_memory=False
).columns.tolist()

available = [field for field in fields if field in headers]

df = pd.read_csv(
    RAW_FILE,
    usecols=available,
    low_memory=False
)

print("IRON SHIELD | LIFECYCLE DURATION QUALITY")
print("=" * 75)
print(f"Source records: {len(df):,}")

for stage in stages:
    value_field = f"timeline.{stage}.value"

    values = pd.to_numeric(
        df[value_field],
        errors="coerce"
    )

    unit_fields = [
        f"timeline.{stage}.unit.{unit}"
        for unit in [
            "Seconds",
            "Minutes",
            "Hours",
            "Days",
            "Weeks",
            "Months",
            "Years",
            "Unknown",
            "NA",
        ]
        if f"timeline.{stage}.unit.{unit}" in df.columns
    ]

    unit_matrix = df[unit_fields].fillna(False).astype(bool)
    unit_count = unit_matrix.sum(axis=1)

    print(f"\n{stage.upper()} DURATION")
    print("-" * 75)
    print(f"Numeric values populated: {values.notna().sum():,}")
    print(f"Missing numeric values: {values.isna().sum():,}")
    print(f"Zero or negative values: {(values.notna() & (values <= 0)).sum():,}")
    print(f"Positive numeric values: {(values > 0).sum():,}")

    print("\nDURATION DISTRIBUTION BY UNIT")

    rows = []

    for field in unit_fields:
        unit = field.split(".")[-1]

        selected = df[field].fillna(False).astype(bool)
        unit_values = values[selected & values.notna()]

        rows.append({
            "unit": unit,
            "unit_records": int(selected.sum()),
            "numeric_values": int(unit_values.notna().sum()),
            "missing_values": int((selected & values.isna()).sum()),
            "zero_or_negative": int((unit_values <= 0).sum()),
            "minimum": unit_values.min() if len(unit_values) else None,
            "median": unit_values.median() if len(unit_values) else None,
            "p95": unit_values.quantile(0.95) if len(unit_values) else None,
            "maximum": unit_values.max() if len(unit_values) else None,
        })

    report = pd.DataFrame(rows)

    print(
        report.round(2).to_string(index=False)
    )

    print("\nUNIT CONSISTENCY")
    print(f"Records with multiple units: {(unit_count > 1).sum():,}")
    print(f"Records with no unit: {(unit_count == 0).sum():,}")
    print(
        "Populated values without a unit: "
        f"{(values.notna() & (unit_count == 0)).sum():,}"
    )

print("\nLIFECYCLE DURATION QUALITY AUDIT COMPLETED")
