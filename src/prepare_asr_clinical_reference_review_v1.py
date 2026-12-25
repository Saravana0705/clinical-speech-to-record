import csv
import json
import hashlib

from pathlib import Path

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path
)


ROOT = Path(".")

OUTPUT = (
    ROOT / "results/evaluation/"
    "asr_clinical_reference_review_v1"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


split = read_json(
    ROOT / "configs/primock57_split_v1.json"
)

assert len(DEVELOPMENT) == 12

assert set(DEVELOPMENT) == set(
    split["development"]
)

assert len(split["evaluation_reserved"]) == 45

assert not (
    set(DEVELOPMENT)
    & set(split["evaluation_reserved"])
)


scorer_hash = sha256(
    ROOT / "src/evaluate_asr_development.py"
)

assert scorer_hash == (
    "ee7a0dab90a097b6889defd74baea49a9b"
    "4c07d819d642e65151b78d361c4b22"
)


rows = []
sources = []


for case in DEVELOPMENT:

    path = reference_path(ROOT, case)

    reference = read_json(path)

    assert reference["case_id"] == case

    assert reference["dataset_commit"] == (
        DATASET_COMMIT
    )

    utterances = reference["utterances"]

    sources.append({
        "case_id": case,
        "reference_path": path.as_posix(),
        "reference_sha256": sha256(path),
        "utterances": len(utterances)
    })

    for index, utterance in enumerate(utterances):

        assert utterance["speaker"] in {
            "doctor", "patient"
        }

        rows.append({
            "row_id": f"{case}_{index:04d}",
            "case_id": case,
            "utterance_index": index,
            "speaker": utterance["speaker"],
            "reference_text": utterance["text"],
            "clinical_spans": "",
            "review_status": "",
            "review_notes": ""
        })

    print(case, "| Utterances:", len(utterances))


assert len(rows) == 1506

assert len({
    row["row_id"]
    for row in rows
}) == len(rows)


fieldnames = [
    "row_id",
    "case_id",
    "utterance_index",
    "speaker",
    "reference_text",
    "clinical_spans",
    "review_status",
    "review_notes"
]


worksheet = (
    OUTPUT / "clinical_reference_review_v1.csv"
)

manifest_path = (
    OUTPUT / "clinical_reference_manifest_v1.json"
)


assert not worksheet.exists(), (
    "Worksheet already exists. "
    "Do not overwrite manual annotations."
)

assert not manifest_path.exists(), (
    "Manifest already exists."
)


with worksheet.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(rows)


manifest = {
    "experiment_id": (
        "asr_clinical_reference_review_v1"
    ),
    "dataset_commit": DATASET_COMMIT,
    "development_cases": len(DEVELOPMENT),
    "reference_utterances": len(rows),
    "scorer_sha256": scorer_hash,
    "reference_sources": sources,
    "initial_worksheet_sha256": sha256(worksheet),
    "asr_hypotheses_used_for_preparation": False,
    "reserved_evaluation_cases_used": False
}


manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


print("\nDevelopment cases:", len(DEVELOPMENT))
print("Reference review rows:", len(rows))
print("Worksheet:", worksheet)
print("Manifest:", manifest_path)
print("Reserved evaluation cases used: False")

print("\nCLINICAL REFERENCE WORKSHEET: READY")