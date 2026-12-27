"""Extend the frozen lexical benchmark to Azure."""

import csv
import json
import hashlib
import math
import jiwer

from pathlib import Path

from evaluate_asr_development import (
    normalize,
    canonicalize
)

from run_asr_azure_development_v1 import (
    checkpoint_status,
    parse_native
)


OMI = Path(
    "results/evaluation/asr_omi_medical_comparison_v1"
)

DEEPGRAM = Path(
    "results/evaluation/asr_deepgram_development_v1"
)

AZURE = Path(
    "results/asr/azure_mai_transcribe_2_5_eu_dev_v1"
)

OUTPUT = Path(
    "results/evaluation/asr_azure_development_v1"
)

AZURE_ID = "Azure_MAI_Transcribe_2_5"
DEEPGRAM_ID = "Deepgram_Nova3_Medical"


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_jsonl(path):

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    assert len(rows) == 24
    assert len({row["id"] for row in rows}) == 24

    return rows


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def score_model(model, references, hypotheses):

    assert set(references) == set(hypotheses)

    counts = {
        "reference_words": 0,
        "reference_characters": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "word_errors": 0,
        "character_errors": 0
    }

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

        counts["reference_words"] += (
            w.hits + w.substitutions + w.deletions
        )

        counts["reference_characters"] += (
            c.hits + c.substitutions + c.deletions
        )

        counts["substitutions"] += w.substitutions
        counts["deletions"] += w.deletions
        counts["insertions"] += w.insertions

        counts["word_errors"] += (
            w.substitutions
            + w.deletions
            + w.insertions
        )

        counts["character_errors"] += (
            c.substitutions
            + c.deletions
            + c.insertions
        )

    assert counts["reference_words"] == 16446

    return {
        "model": model,
        "recordings": 24,
        **counts,
        "wer_pct": (
            counts["word_errors"]
            / counts["reference_words"] * 100
        ),
        "cer_pct": (
            counts["character_errors"]
            / counts["reference_characters"] * 100
        )
    }


def main():

    assert not OUTPUT.exists(), (
        "Azure lexical output already exists."
    )

    refs_path = OMI / "inputs/refs.jsonl"

    assert sha256(refs_path) == (
        "9f968df98b89993dce7efc329b6d700e099857e8a370532784fce7f8faa91cc5"
    )

    references = {
        row["id"]: row
        for row in read_jsonl(refs_path)
    }

    historical_manifest = read_json(
        OMI / "omi_input_manifest_v1.json"
    )

    assert len(historical_manifest["models"]) == 10

    assert historical_manifest[
        "reserved_evaluation_cases_used"
    ] is False

    for name, digest in (
        historical_manifest["export_sha256"].items()
    ):

        assert sha256(OMI / "inputs" / name) == digest

    predictions = {}

    for model in historical_manifest["models"]:

        predictions[model] = {
            row["id"]: row["prediction"]
            for row in read_jsonl(
                OMI / "inputs" / f"{model}.jsonl"
            )
        }

    deepgram_path = (
        DEEPGRAM / "omi_inputs"
        / f"{DEEPGRAM_ID}.jsonl"
    )

    assert sha256(deepgram_path) == (
        "f8438525269b8205980fb5ee975b24a528ab4d601d35c48ba7ae346123bfd094"
    )

    predictions[DEEPGRAM_ID] = {
        row["id"]: row["prediction"]
        for row in read_jsonl(deepgram_path)
    }

    print("Frozen historical predictions: PASS")

    azure_manifest_path = (
        AZURE / "input_manifest_v1.json"
    )

    azure_manifest = read_json(azure_manifest_path)

    manifest_hash = sha256(azure_manifest_path)

    entries = azure_manifest["recordings"]

    assert len(entries) == 24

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

    azure_predictions = {}

    for entry in entries:

        assert checkpoint_status(
            entry,
            manifest_hash
        ) == "PASS"

        case = entry["case_id"]
        speaker = entry["speaker"]

        recording_id = f"{case}_{speaker}"

        assert recording_id not in azure_predictions

        folder = (
            AZURE / "recordings"
            / case / speaker
        )

        native = read_json(
            folder / "native_response.json"
        )

        transcript, word_text, summary = parse_native(
            native,
            entry["duration_seconds"]
        )

        assert summary["status"] == "PASS"

        assert transcript == (
            folder / "transcript.txt"
        ).read_text(encoding="utf-8")

        assert word_text == (
            folder / "word_transcript.txt"
        ).read_text(encoding="utf-8")

        azure_predictions[recording_id] = word_text

    assert set(azure_predictions) == expected_ids

    predictions[AZURE_ID] = azure_predictions

    assert len(predictions) == 12

    print("Azure recording checkpoints: 24/24 PASS")

    old_csv = (
        DEEPGRAM
        / "asr_11_model_lexical_comparison_v1.csv"
    )

    with old_csv.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        historical_results = {
            row["model"]: row
            for row in csv.DictReader(file)
        }

    assert len(historical_results) == 11

    assert set(historical_results) == (
        set(predictions) - {AZURE_ID}
    )

    results = []
    regressions = 0

    for model, hypotheses in predictions.items():

        row = score_model(
            model,
            references,
            hypotheses
        )

        if model != AZURE_ID:

            old = historical_results[model]

            assert set(row) == set(old)

            for key, value in row.items():

                if key == "model":

                    assert value == old[key]

                else:

                    assert math.isclose(
                        float(value),
                        float(old[key]),
                        rel_tol=0,
                        abs_tol=1e-10
                    ), (model, key, value, old[key])

            regressions += 1

        results.append(row)

    assert regressions == 11

    assert len({
        row["reference_characters"]
        for row in results
    }) == 1

    results.sort(
        key=lambda row: row["wer_pct"]
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    csv_path = (
        OUTPUT / "asr_12_model_lexical_comparison_v1.csv"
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

    inputs = OUTPUT / "omi_inputs"

    inputs.mkdir()

    prediction_path = (
        inputs / f"{AZURE_ID}.jsonl"
    )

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
                    azure_predictions[recording_id]
                )
            }

            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    verification = {
        "models": 12,
        "recordings": 24,
        "historical_model_regressions": regressions,
        "reference_sha256": sha256(refs_path),
        "azure_input_manifest_sha256": manifest_hash,
        "azure_prediction_sha256": sha256(prediction_path),
        "deepgram_prediction_sha256": sha256(deepgram_path),
        "historical_lexical_csv_sha256": sha256(old_csv),
        "combined_lexical_csv_sha256": sha256(csv_path),
        "reserved_evaluation_cases_used": False,
        "api_requests_submitted": 0
    }

    (OUTPUT / "lexical_verification_v1.json").write_text(
        json.dumps(verification, indent=2),
        encoding="utf-8"
    )

    print("\nTWELVE-MODEL LEXICAL LEADERBOARD\n")

    for rank, row in enumerate(results, 1):

        print(
            f"{rank:2d}. {row['model']:30s} "
            f"WER: {row['wer_pct']:7.4f}% "
            f"CER: {row['cer_pct']:7.4f}%"
        )

    print("\nHistorical model regressions: 11/11 PASS")
    print("Reference recordings: 24")
    print("Models evaluated: 12")
    print("Reserved evaluation cases used: False")
    print("API requests submitted: 0")
    print("\nTWELVE-MODEL LEXICAL COMPARISON: PASS")


if __name__ == "__main__":

    main()
