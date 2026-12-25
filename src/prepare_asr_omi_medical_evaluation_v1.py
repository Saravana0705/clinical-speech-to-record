
"""Prepare verified existing PriMock57 transcripts for Omi scoring."""

import csv
import hashlib
import json
import re
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path

import jiwer

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path,
    normalize,
    canonicalize
)


ROOT = Path(__file__).resolve().parents[1]
ASR = ROOT / "results/asr"
EVAL = ROOT / "results/evaluation"

HISTORICAL = EVAL / "asr_open_model_comparison_v5"

OUTPUT = EVAL / "asr_omi_medical_comparison_v1"
INPUTS = OUTPUT / "inputs"

DATASET = "primock57_development_role_separated"

CASES = list(DEVELOPMENT)
ROLES = ["doctor", "patient"]

MODELS = {
    "B0_Whisper_small_en":
        "small_en_cpu_int8_words_v2",

    "O1_Whisper_large_v3":
        "large_v3_gpu_fp16_words_dev_v1/large-v3",

    "O2_Parakeet":
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",

    "O3_Qwen3_ASR_1_7B":
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2",

    "O18_Cohere_Transcribe_2":
        "cohere_development_evidence_v1/scoring_v1/common/"
        "cohere_transcribe_2_gpu_fp16_words_dev_v1",

    "O19_Cohere_Nano":
        "cohere_development_evidence_v1/scoring_v1/common/"
        "cohere_transcribe_2_nano_gpu_fp16_words_dev_v1",

    "MedASR":
        "medasr_development_evidence_v1/development/common",

    "TranscribePsy2_0_6B":
        "transcribepsy2_development_evidence_v1/common",

    "Granite_TurboCTC_470M":
        "granite_turboctc_development_execution_v1/development/common",

    "Canary_Qwen_2_5B":
        "canary_qwen_development_execution_v1"
}

SCORER_SHA256 = (
    "ee7a0dab90a097b6889defd74baea49a9b"
    "4c07d819d642e65151b78d361c4b22"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def clean_reference(text):

    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:
        text = text.replace(marker, " ")

    assert not re.findall(r"<[^>]+>", text)

    return text


def normalized(text):
    return canonicalize(normalize(text))


def write_jsonl(path, rows):

    with path.open("x", encoding="utf-8") as file:

        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def historical_regression(reference, hypothesis, expected):

    ref = normalized(reference)
    hyp = normalized(hypothesis)

    words = jiwer.process_words(ref, hyp)

    chars = jiwer.process_characters(
        "".join(ref.split()),
        "".join(hyp.split())
    )

    actual = {
        "reference_words":
            words.hits + words.substitutions + words.deletions,

        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,

        "word_errors":
            words.substitutions + words.deletions + words.insertions,

        "reference_characters":
            chars.hits + chars.substitutions + chars.deletions,

        "character_substitutions": chars.substitutions,
        "character_deletions": chars.deletions,
        "character_insertions": chars.insertions,

        "character_errors":
            chars.substitutions + chars.deletions + chars.insertions
    }

    for field, value in actual.items():

        assert value == int(expected[field]), (
            expected["model"],
            expected["case_id"],
            expected["speaker"],
            field,
            value,
            expected[field]
        )


def main():

    assert version("jiwer") == "4.0.0"

    assert not INPUTS.exists(), (
        "Input directory already exists. Preserve it."
    )

    assert sha256(
        ROOT / "src/evaluate_asr_development.py"
    ) == SCORER_SHA256

    split_path = ROOT / "configs/primock57_split_v1.json"
    split = read_json(split_path)

    assert len(CASES) == 12
    assert len(split["development"]) == 12
    assert set(CASES) == set(split["development"])

    assert len(set(split["evaluation_reserved"])) == 45

    assert not (
        set(CASES) & set(split["evaluation_reserved"])
    )

    assert split["dataset_commit"] == DATASET_COMMIT

    verification_path = (
        HISTORICAL / "benchmark_verification.json"
    )

    verification = read_json(verification_path)

    assert verification["status"] == "PASS"
    assert verification["version"] == 5

    assert verification["full_recording_evaluations"] == 240
    assert verification["reserved_cases_scored"] is False
    assert set(verification["full_models"]) == set(MODELS)

    expected_hashes = verification["input_sha256"]

    source_hashes = {}

    def verified_json(path):

        relative = path.relative_to(ROOT).as_posix()
        actual = sha256(path)

        assert relative in expected_hashes, (
            "Missing historical source identity",
            relative
        )

        assert actual == expected_hashes[relative], (
            "Historical source hash mismatch",
            relative
        )

        source_hashes[relative] = actual

        return read_json(path)

    assert sha256(split_path) == expected_hashes[
        split_path.relative_to(ROOT).as_posix()
    ]

    print("Development split and V5 evidence: PASS")

    historical_path = (
        HISTORICAL / "full_transcript_per_recording.csv"
    )

    old_rows = read_csv(historical_path)

    historical = {
        (row["model"], row["case_id"], row["speaker"]): row
        for row in old_rows
    }

    assert len(old_rows) == len(historical) == 240

    assert set(historical) == set(
        product(MODELS, CASES, ROLES)
    )

    references = {}
    reference_paths = {}

    for case in CASES:

        path = reference_path(ROOT, case)

        data = verified_json(path)

        assert data["case_id"] == case
        assert data["dataset_commit"] == DATASET_COMMIT

        for role in ROLES:

            text = " ".join(
                clean_reference(u["text"])
                for u in data["utterances"]
                if u["speaker"] == role
            )

            assert text.strip()

            references[(case, role)] = text
            reference_paths[(case, role)] = path

    assert len(references) == 24

    assert sum(
        len(normalized(text).split())
        for text in references.values()
    ) == 16446

    print("Reference identity and lexical coverage: PASS")

    reference_rows = []
    perfect_rows = []

    for (case, role), text in references.items():

        identity = {
            "dataset": DATASET,
            "id": f"{case}_{role}"
        }

        reference_rows.append({
            **identity,
            "language": "en",
            "reference": text
        })

        perfect_rows.append({
            **identity,
            "status": "ok",
            "prediction": text
        })

    predictions = {}
    regression_rows = []
    audio_identity = {}
    anomalies = []
    coverage = Counter()

    for model, experiment in MODELS.items():

        rows = []

        for case in CASES:

            if model != "Canary_Qwen_2_5B":

                path = (
                    ASR / experiment / case /
                    "asr_transcript.json"
                )

                data = verified_json(path)

                assert data["case_id"] == case
                assert data["dataset_commit"] == DATASET_COMMIT

            for role in ROLES:

                if model == "Canary_Qwen_2_5B":

                    path = (
                        ASR / experiment / "recordings" /
                        case / f"{role}.json"
                    )

                    details = verified_json(path)

                    assert details["case_id"] == case
                    assert details["role"] == role

                    assert details["full_audio_coverage"] is True

                    text = " ".join(
                        chunk["transcription"].strip()
                        for chunk in details["chunks"]
                        if chunk["transcription"].strip()
                    )

                    assert text == details["transcription"]

                    for chunk in details["chunks"]:

                        if chunk["generation_limit_possible"]:

                            anomalies.append((
                                case,
                                role,
                                chunk["chunk_index"]
                            ))

                else:

                    details = data["roles"][role]

                    text = " ".join(
                        word["text"]
                        for segment in details["segments"]
                        for word in segment.get("words", [])
                    )

                key = (case, role)

                audio_hash = details["audio_sha256"]

                if key not in audio_identity:
                    audio_identity[key] = audio_hash

                assert audio_identity[key] == audio_hash

                historical_regression(
                    references[key],
                    text,
                    historical[(model, case, role)]
                )

                rows.append({
                    "dataset": DATASET,
                    "id": f"{case}_{role}",
                    "status": "ok",
                    "prediction": text
                })

                regression_rows.append({
                    "model": model,
                    "case_id": case,
                    "speaker": role,
                    "historical_edit_count_regression": "PASS",
                    "reference_sha256":
                        sha256(reference_paths[key]),
                    "asr_path":
                        path.relative_to(ROOT).as_posix(),
                    "asr_sha256":
                        sha256(path),
                    "audio_sha256": audio_hash,
                    "empty_prediction": not bool(text.strip())
                })

                coverage[model] += 1

        assert len(rows) == 24

        predictions[model] = rows

        print(model, "| 24/24 regressions: PASS")

    assert len(regression_rows) == 240
    assert len(audio_identity) == 24

    assert all(
        coverage[model] == 24
        for model in MODELS
    )

    assert anomalies == [
        ("day5_consultation06", "patient", 19)
    ]

    expected_ids = {
        row["id"] for row in reference_rows
    }

    for rows in predictions.values():

        assert len(rows) == len(expected_ids)

        assert {
            row["id"] for row in rows
        } == expected_ids

    # Write only after all validations pass.

    INPUTS.mkdir(parents=True, exist_ok=False)

    write_jsonl(INPUTS / "refs.jsonl", reference_rows)

    write_jsonl(
        INPUTS / "reference_self_check.jsonl",
        perfect_rows
    )

    for model, rows in predictions.items():

        write_jsonl(
            INPUTS / f"{model}.jsonl",
            rows
        )

    regression_path = (
        OUTPUT / "omi_input_historical_regression.csv"
    )

    with regression_path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(regression_rows[0])
        )

        writer.writeheader()
        writer.writerows(regression_rows)

    manifest = {
        "experiment_id": "asr_omi_medical_comparison_v1",

        "dataset_id": DATASET,
        "dataset_commit": DATASET_COMMIT,
        "development_cases": CASES,

        "recordings": 24,
        "models": list(MODELS),

        "prediction_rows": 240,
        "historical_regression_passes": 240,

        "reference_policy":
            "Stored utterance order; known annotation markers removed",

        "hypothesis_policy":
            "Stored word-entry order or saved Canary-Qwen transcript",

        "historical_normalization_used_for_export": False,
        "timestamp_filtering": False,

        "generation_anomalies_retained": anomalies,

        "empty_predictions": sum(
            row["empty_prediction"]
            for row in regression_rows
        ),

        "manual_transcript_corrections": 0,
        "excluded_recordings": 0,

        "reserved_evaluation_cases_used": False,
        "asr_inference_repeated": False,

        "historical_verification_sha256":
            sha256(verification_path),

        "historical_per_recording_sha256":
            sha256(historical_path),

        "source_sha256": source_hashes,

        "export_sha256": {
            path.name: sha256(path)
            for path in sorted(INPUTS.glob("*.jsonl"))
        }
    }

    with (
        OUTPUT / "omi_input_manifest_v1.json"
    ).open("x", encoding="utf-8") as file:

        json.dump(manifest, file, indent=2)

    print("\nDevelopment cases:", len(CASES))
    print("Reference recordings:", len(references))
    print("ASR configurations:", len(MODELS))
    print("Prediction rows:", len(regression_rows))
    print("Historical regressions: 240/240 PASS")
    print("Generation anomalies retained:", len(anomalies))
    print("Manual transcript corrections: 0")
    print("Excluded recordings: 0")
    print("Reserved evaluation cases used: False")
    print("ASR inference repeated: False")

    print("\nOMI MEDICAL SCORING INPUT PREPARATION: PASS")


if __name__ == "__main__":
    main()
