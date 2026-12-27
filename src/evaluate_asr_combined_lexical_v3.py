"""Extend the frozen lexical benchmark to Speechmatics Oak 1."""

import csv
import json
import math

from pathlib import Path
from importlib.metadata import version

from evaluate_asr_combined_lexical_v2 import (
    read_json,
    read_jsonl,
    sha256,
    score_model
)

assert version("jiwer") == "4.0.0"

evaluation = Path("results/evaluation")

omi = evaluation / "asr_omi_medical_comparison_v1"
deepgram = evaluation / "asr_deepgram_development_v1"
azure = evaluation / "asr_azure_development_v1"

root = Path(
    "results/asr/speechmatics_oak_1_eu_dev_v1"
)

output = evaluation / "asr_speechmatics_development_v1"

model_id = "Speechmatics_Oak_1"

assert not output.exists(), output

refs_path = omi / "inputs/refs.jsonl"

assert sha256(refs_path) == (
    "9f968df98b89993dce7efc329b6d700e099857e8a370532784fce7f8faa91cc5"
)

references = {
    row["id"]: row
    for row in read_jsonl(refs_path)
}

split = read_json(
    Path("configs/primock57_split_v1.json")
)

expected_ids = {
    f"{case}_{speaker}"
    for case in split["development"]
    for speaker in ["doctor", "patient"]
}

assert len(expected_ids) == 24
assert set(references) == expected_ids

assert not (
    set(split["development"])
    & set(split["evaluation_reserved"])
)

manifest = read_json(
    omi / "omi_input_manifest_v1.json"
)

assert len(manifest["models"]) == 10
assert manifest["reserved_evaluation_cases_used"] is False

for name, digest in manifest["export_sha256"].items():
    assert sha256(omi / "inputs" / name) == digest

paths = {
    model: omi / "inputs" / f"{model}.jsonl"
    for model in manifest["models"]
}

paths["Deepgram_Nova3_Medical"] = (
    deepgram / "omi_inputs/Deepgram_Nova3_Medical.jsonl"
)

paths["Azure_MAI_Transcribe_2_5"] = (
    azure / "omi_inputs/Azure_MAI_Transcribe_2_5.jsonl"
)

verification = read_json(
    azure / "lexical_verification_v1.json"
)

assert sha256(
    paths["Deepgram_Nova3_Medical"]
) == verification["deepgram_prediction_sha256"]

assert sha256(
    paths["Azure_MAI_Transcribe_2_5"]
) == verification["azure_prediction_sha256"]

old_csv = azure / "asr_12_model_lexical_comparison_v1.csv"

assert sha256(old_csv) == (
    verification["combined_lexical_csv_sha256"]
)

with old_csv.open(
    encoding="utf-8-sig",
    newline=""
) as file:

    historical = {
        row["model"]: row
        for row in csv.DictReader(file)
    }

assert len(historical) == 12
assert set(paths) == set(historical)

results = []

for model, path in paths.items():

    predictions = {
        row["id"]: row["prediction"]
        for row in read_jsonl(path)
    }

    result = score_model(
        model, references, predictions
    )

    previous = historical[model]

    assert set(result) == set(previous)

    for key, value in result.items():

        if key == "model":
            assert value == previous[key]

        else:
            assert math.isclose(
                float(value),
                float(previous[key]),
                rel_tol=0,
                abs_tol=1e-10
            ), (model, key)

    results.append(result)

    print(model, "| Historical regression: PASS")

assert len(results) == 12

print("\nHistorical model regressions: 12/12 PASS")

input_manifest_path = root / "input_manifest_v1.json"

manifest_hash = sha256(input_manifest_path)

assert manifest_hash == (
    "a23591453d7f5e0581fbb270bdb3afeff2ed1a2747cc8bd000edea2e85800458"
)

recordings = read_json(input_manifest_path)["recordings"]

assert len(recordings) == 24

predictions = {}
prediction_hashes = {}

for entry in recordings:

    case = entry["case_id"]
    speaker = entry["speaker"]

    recording_id = f"{case}_{speaker}"

    assert recording_id in expected_ids
    assert recording_id not in predictions

    folder = root / "recordings" / case / speaker

    summary = read_json(folder / "summary.json")

    assert summary["status"] == "PASS"

    evidence = read_json(
        folder / "evidence_sha256.json"
    )

    for name, digest in evidence.items():
        assert sha256(folder / name) == digest

    assert read_json(
        folder / "deletion_http.json"
    )["status"] == 200

    word_path = folder / "word_transcript.txt"

    assert word_path.name in evidence

    predictions[recording_id] = (
        word_path.read_text(encoding="utf-8-sig")
    )

    prediction_hashes[recording_id] = sha256(word_path)

assert set(predictions) == expected_ids

speechmatics_result = score_model(
    model_id, references, predictions
)

results.append(speechmatics_result)

assert len(results) == 13

assert len({
    row["reference_words"]
    for row in results
}) == 1

assert len({
    row["reference_characters"]
    for row in results
}) == 1

results.sort(key=lambda row: float(row["wer_pct"]))

output.mkdir(parents=True, exist_ok=False)

csv_path = (
    output / "asr_13_model_lexical_comparison_v1.csv"
)

with csv_path.open(
    "x",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

omi_inputs = output / "omi_inputs"
omi_inputs.mkdir()

prediction_path = omi_inputs / f"{model_id}.jsonl"

with prediction_path.open(
    "x",
    encoding="utf-8"
) as file:

    for recording_id, reference in references.items():

        row = {
            "dataset": reference["dataset"],
            "id": recording_id,
            "status": "ok",
            "prediction": predictions[recording_id]
        }

        file.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )

record = {
    "models": 13,
    "recordings": 24,
    "historical_model_regressions": 12,
    "reference_sha256": sha256(refs_path),
    "speechmatics_input_manifest_sha256": manifest_hash,
    "speechmatics_prediction_sha256": sha256(prediction_path),
    "speechmatics_word_transcript_sha256": prediction_hashes,
    "historical_lexical_csv_sha256": sha256(old_csv),
    "combined_lexical_csv_sha256": sha256(csv_path),
    "reserved_evaluation_cases_used": False,
    "api_requests_submitted": 0
}

(output / "lexical_verification_v1.json").write_text(
    json.dumps(record, indent=2),
    encoding="utf-8"
)

print("\nTHIRTEEN-MODEL LEXICAL LEADERBOARD\n")

for rank, row in enumerate(results, 1):

    print(
        f"{rank:2d}. {row['model']:30s} "
        f"WER: {row['wer_pct']:7.4f}% "
        f"CER: {row['cer_pct']:7.4f}%"
    )

print("\nReference recordings: 24")
print("Project-normalized reference words: 16446")
print("Models evaluated: 13")
print("Historical regressions: 12/12 PASS")
print("Reserved evaluation cases used: False")
print("API requests submitted: 0")

print("\nTHIRTEEN-MODEL LEXICAL COMPARISON: PASS")
