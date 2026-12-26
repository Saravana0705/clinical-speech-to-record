import csv
import json
import sys
import hashlib
import jiwer

from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from evaluate_asr_development import (
    normalize,
    canonicalize
)

omi = Path(
    "results/evaluation/"
    "asr_omi_medical_comparison_v1"
)

output = Path(
    "results/evaluation/"
    "asr_deepgram_development_v1"
)

deepgram = Path(
    "results/asr/"
    "deepgram_nova3_medical_eu_dev_v1"
)

def read_jsonl(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

references = {
    row["id"]: row
    for row in read_jsonl(
        omi / "inputs/refs.jsonl"
    )
}

assert len(references) == 24

manifest = json.loads(
    (deepgram / "input_manifest_v3.json")
    .read_text(encoding="utf-8")
)

models = [
    "B0_Whisper_small_en",
    "O1_Whisper_large_v3",
    "O2_Parakeet",
    "O3_Qwen3_ASR_1_7B",
    "O18_Cohere_Transcribe_2",
    "O19_Cohere_Nano",
    "MedASR",
    "TranscribePsy2_0_6B",
    "Granite_TurboCTC_470M",
    "Canary_Qwen_2_5B"
]

predictions = {}

for model in models:

    rows = read_jsonl(
        omi / "inputs" / f"{model}.jsonl"
    )

    assert len(rows) == 24

    predictions[model] = {
        row["id"]: row["prediction"]
        for row in rows
    }

deepgram_predictions = {}

for entry in manifest["recordings"]:

    case = entry["case_id"]
    speaker = entry["speaker"]

    recording_id = f"{case}_{speaker}"

    folder = (
        deepgram / "recordings"
        / case / speaker
    )

    native_path = folder / "native_response.json"

    summary = json.loads(
        (folder / "summary.json")
        .read_text(encoding="utf-8")
    )

    assert sha256(native_path) == (
        summary["native_response_sha256"]
    )

    if summary["status"] != "PASS":

        eligibility = json.loads(
            (folder / "lexical_eligibility_v1.json")
            .read_text(encoding="utf-8")
        )

        assert eligibility[
            "lexical_evaluation_eligible"
        ] is True

        assert eligibility[
            "native_response_sha256"
        ] == sha256(native_path)

    data = json.loads(
        native_path.read_text(encoding="utf-8")
    )

    alternative = (
        data["results"]["channels"][0]
        ["alternatives"][0]
    )

    deepgram_predictions[recording_id] = (
        " ".join(
            word["word"]
            for word in alternative["words"]
        )
    )

assert len(deepgram_predictions) == 24

model_id = "Deepgram_Nova3_Medical"

predictions[model_id] = deepgram_predictions

assert len(predictions) == 11

results = []

for model, hypotheses in predictions.items():

    assert set(hypotheses) == set(references)

    reference_words = 0
    reference_chars = 0
    word_errors = 0
    char_errors = 0

    substitutions = 0
    deletions = 0
    insertions = 0

    for recording_id, row in references.items():

        ref = canonicalize(
            normalize(row["reference"])
        )

        hyp = canonicalize(
            normalize(hypotheses[recording_id])
        )

        w = jiwer.process_words(ref, hyp)

        c = jiwer.process_characters(
            "".join(ref.split()),
            "".join(hyp.split())
        )

        reference_words += (
            w.hits + w.substitutions + w.deletions
        )

        reference_chars += (
            c.hits + c.substitutions + c.deletions
        )

        substitutions += w.substitutions
        deletions += w.deletions
        insertions += w.insertions

        word_errors += (
            w.substitutions + w.deletions + w.insertions
        )

        char_errors += (
            c.substitutions + c.deletions + c.insertions
        )

    assert reference_words == 16446

    if model == model_id:

        assert word_errors == 2029

    results.append({
        "model": model,
        "recordings": 24,
        "reference_words": reference_words,
        "reference_characters": reference_chars,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "word_errors": word_errors,
        "character_errors": char_errors,
        "wer_pct": word_errors / reference_words * 100,
        "cer_pct": char_errors / reference_chars * 100
    })

results.sort(
    key=lambda row: row["wer_pct"]
)

assert len({
    row["reference_characters"]
    for row in results
}) == 1

print("\nSTANDARDIZED LEXICAL COMPARISON\n")

for rank, row in enumerate(results, 1):

    print(
        f"{rank:2d}. "
        f"{row['model']:30s} "
        f"WER: {row['wer_pct']:7.4f}% "
        f"CER: {row['cer_pct']:7.4f}%"
    )

path = output / "asr_11_model_lexical_comparison_v1.csv"

assert not path.exists()

with path.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

# Prepare Deepgram predictions for Omi evaluation
# without modifying the existing ten-model inputs.

inputs = output / "omi_inputs"

inputs.mkdir(parents=True, exist_ok=True)

prediction_path = (
    inputs / f"{model_id}.jsonl"
)

assert not prediction_path.exists()

with prediction_path.open(
    "x",
    encoding="utf-8"
) as file:

    for recording_id, reference in references.items():

        row = {
            "dataset": reference["dataset"],
            "id": recording_id,
            "status": "ok",
            "prediction": (
                deepgram_predictions[recording_id]
            )
        }

        file.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )

print("\nModels evaluated:", len(results))
print("Reference recordings:", len(references))
print("CER whitespace removed: True")

print(
    "Frozen reference SHA256:",
    sha256(omi / "inputs/refs.jsonl")
)

print(
    "Deepgram prediction SHA256:",
    sha256(prediction_path)
)

print("API requests submitted: 0")
print("Reserved cases used: False")

print("\nELEVEN-MODEL LEXICAL COMPARISON: PASS")
