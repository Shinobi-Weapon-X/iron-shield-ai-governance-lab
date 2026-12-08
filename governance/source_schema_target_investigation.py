from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "vcdb"

raw_files = list(RAW_DIR.rglob("*.csv"))

if not raw_files:
    raise FileNotFoundError(
        "No original VCDB CSV file found under data/raw/vcdb."
    )

raw_file = max(raw_files, key=lambda path: path.stat().st_size)

print("IRON SHIELD | VCDB SOURCE SCHEMA INVESTIGATION")
print("=" * 75)

print(f"\nSource file: {raw_file.relative_to(ROOT)}")
print(f"Source size: {raw_file.stat().st_size / (1024 ** 2):.2f} MB")

# Read only the header. No incident records are loaded.
headers = pd.read_csv(
    raw_file,
    nrows=0,
    low_memory=False
).columns.tolist()

print(f"\nOriginal source fields: {len(headers):,}")

groups = {
    "DISCOVERY": (
        "discovery."
    ),
    "IMPACT": (
        "impact."
    ),
    "ACTION": (
        "action."
    ),
    "ASSET": (
        "asset."
    ),
    "ACTOR": (
        "actor."
    ),
    "TIMELINE": (
        "timeline."
    ),
    "VICTIM": (
        "victim."
    ),
}

for group, prefix in groups.items():
    fields = [
        field for field in headers
        if field.startswith(prefix)
    ]

    print(f"\n{group} FIELDS: {len(fields):,}")
    print("-" * 75)

    for field in fields:
        print(field)

# Identify other potentially relevant fields by name.
keywords = (
    "discovery",
    "impact",
    "severity",
    "loss",
    "asset",
    "action",
    "actor",
    "timeline",
    "victim"
)

matched = [
    field for field in headers
    if any(keyword in field.lower() for keyword in keywords)
]

print("\nADDITIONAL RELEVANT SOURCE FIELDS")
print("-" * 75)

for field in matched:
    print(field)

print("\nNORMALIZED DATASET COVERAGE")
print("-" * 75)

normalized_file = (
    ROOT / "data" / "processed" / "vcdb_normalized.csv"
)

normalized = pd.read_csv(
    normalized_file,
    nrows=0
)

normalized_fields = set(normalized.columns)

for group, prefix in groups.items():
    source_fields = [
        field for field in headers
        if field.startswith(prefix)
    ]

    retained = [
        field for field in source_fields
        if field in normalized_fields
    ]

    print(
        f"{group}: {len(retained)} of "
        f"{len(source_fields)} source fields retained"
    )

print("\nSOURCE SCHEMA INVESTIGATION COMPLETED")
