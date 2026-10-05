from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/manifests/primock57_manifest.csv"
CONFIG = ROOT / "configs/primock57_split_v1.json"
OUTPUT = ROOT / "data/manifests/primock57_manifest_split_v1.csv"

SEED = "20261005"
EXPECTED_COMMIT = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"
DEV_COUNTS = {"day1": 3, "day2": 2, "day3": 2, "day4": 2, "day5": 3}
DAY_COUNTS = {"day1": 15, "day2": 10, "day3": 10, "day4": 10, "day5": 12}

with INPUT.open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

ids = [row["case_id"] for row in rows]
assert len(ids) == len(set(ids)) == 57, "Unexpected or duplicate case IDs"
assert {row["dataset_commit"] for row in rows} == {EXPECTED_COMMIT}
assert dict(Counter(case.split("_")[0] for case in ids)) == DAY_COUNTS

def ranking(case_id):
    return hashlib.sha256(f"{SEED}:{case_id}".encode("utf-8")).hexdigest()

development = []
pilot = []

for day, count in DEV_COUNTS.items():
    candidates = sorted(
        [case for case in ids if case.startswith(f"{day}_")],
        key=ranking,
    )
    selected = candidates[:count]
    development.extend(selected)
    pilot.append(selected[0])

reserved = sorted(set(ids) - set(development))

configuration = {
    "dataset": "PriMock57",
    "dataset_commit": EXPECTED_COMMIT,
    "selection_method": "SHA-256 ranking within recording day",
    "seed": SEED,
    "development": sorted(development),
    "pilot": sorted(pilot),
    "evaluation_reserved": reserved,
}

# Prevent an existing allocation from being silently replaced.
if CONFIG.exists():
    existing = json.loads(CONFIG.read_text(encoding="utf-8"))
    if existing != configuration:
        raise SystemExit("Existing split differs. Stop and review before changing it.")

CONFIG.parent.mkdir(parents=True, exist_ok=True)
CONFIG.write_text(
    json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
)

for row in rows:
    case_id = row["case_id"]
    row["split"] = (
        "development" if case_id in development else "evaluation_reserved"
    )
    row["is_pilot"] = str(case_id in pilot).lower()

with OUTPUT.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"Development: {len(development)}")
print(f"Pilot subset: {len(pilot)}")
print(f"Reserved evaluation: {len(reserved)}")
print("Pilot IDs:", ", ".join(sorted(pilot)))
print(f"Split configuration: {CONFIG}")
print(f"Split manifest: {OUTPUT}")