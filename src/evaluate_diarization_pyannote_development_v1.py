import csv
import hashlib
import json
import math
import os
import subprocess

from importlib.metadata import version
from pathlib import Path

os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


ROOT = Path(
    "results/asr/speaker_attribution_mixed_dev_v1"
)

OUTPUT = Path(
    "results/evaluation/asr_speaker_diarization_dev_v1"
)

CASES = (
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
)

MODEL = "pyannote/speaker-diarization-community-1"

REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"

DATASET_COMMIT = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"

COMPONENTS = (
    "reference_speaker_seconds",
    "missed_speech_seconds",
    "false_alarm_seconds",
    "speaker_confusion_seconds"
)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def annotation(case, rows, duration):

    result = Annotation(uri=case)

    for index, row in enumerate(rows):

        start = float(row["start_seconds"])
        end = float(row["end_seconds"])

        assert math.isfinite(start)
        assert math.isfinite(end)
        assert 0 <= start < end <= duration + 0.1

        end = min(end, duration)

        if start < end:

            result[Segment(start, end), index] = row["speaker"]

    assert len(result) > 0

    return result


def score(reference, hypothesis, duration, collar):

    metric = DiarizationErrorRate(
        collar=collar,
        skip_overlap=False
    )

    detail = metric(
        reference,
        hypothesis,
        uem=Timeline(
            segments=[Segment(0, duration)],
            uri=reference.uri
        ),
        detailed=True
    )

    result = {
        "reference_speaker_seconds": float(detail["total"]),
        "missed_speech_seconds": float(detail["missed detection"]),
        "false_alarm_seconds": float(detail["false alarm"]),
        "speaker_confusion_seconds": float(detail["confusion"])
    }

    assert result["reference_speaker_seconds"] > 0
    assert all(value >= -1e-8 for value in result.values())

    result["der_percent"] = (
        100
        * sum(result[key] for key in COMPONENTS[1:])
        / result["reference_speaker_seconds"]
    )

    return result


def regression_test():

    reference = Annotation(uri="synthetic")
    reference[Segment(0, 2)] = "doctor"
    reference[Segment(1, 3)] = "patient"

    hypothesis = Annotation(uri="synthetic")
    hypothesis[Segment(0, 2)] = "SPEAKER_01"
    hypothesis[Segment(1, 3)] = "SPEAKER_00"

    result = score(
        reference, hypothesis, 3, 0.0
    )

    assert math.isclose(
        result["der_percent"], 0.0, abs_tol=1e-8
    )

    exclusive = Annotation(uri="synthetic")
    exclusive[Segment(0, 2)] = "SPEAKER_01"
    exclusive[Segment(2, 3)] = "SPEAKER_00"

    result = score(
        reference, exclusive, 3, 0.0
    )

    assert math.isclose(
        result["der_percent"], 25.0, abs_tol=1e-8
    )

    print("Synthetic DER regression tests: PASS")


def write_csv(path, rows):

    with path.open(
        "x", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    assert not OUTPUT.exists(), OUTPUT

    regression_test()

    split_path = Path(
        "configs/primock57_split_v1.json"
    )

    split = read_json(split_path)

    assert split["dataset_commit"] == DATASET_COMMIT
    assert len(split["development"]) == 12
    assert len(split["evaluation_reserved"]) == 45

    assert set(CASES) <= set(split["development"])
    assert not set(CASES) & set(split["evaluation_reserved"])

    manifest_path = ROOT / "input_manifest_v1.json"

    manifest = read_json(manifest_path)

    inventory = {
        row["case_id"]: row
        for row in manifest["recordings"]
    }

    assert set(inventory) == set(CASES)

    review = read_json(
        ROOT / "listening_review_v1.json"
    )

    assert review["status"] == "PASS"

    evidence = {
        split_path.as_posix(): sha256(split_path),
        manifest_path.as_posix(): sha256(manifest_path),
        Path(__file__).as_posix(): sha256(Path(__file__)),
        (ROOT / "listening_review_v1.json").as_posix():
            sha256(ROOT / "listening_review_v1.json")
    }

    results = []

    for case in CASES:

        item = inventory[case]

        audio = ROOT / item["mixed_recording"]

        assert sha256(audio) == item["mixed_sha256"]

        folder = (
            "pilot"
            if case in split["pilot"]
            else "development"
        )

        reference_path = Path(
            f"data/processed/primock57/{folder}"
            f"/{case}_reference_transcript.json"
        )

        prediction_path = (
            ROOT / "pyannote_full_v1" / f"{case}.json"
        )

        ref = read_json(reference_path)
        pred = read_json(prediction_path)

        assert ref["case_id"] == case
        assert ref["dataset_commit"] == DATASET_COMMIT

        assert pred["case_id"] == case
        assert pred["model_id"] == MODEL
        assert pred["revision"] == REVISION
        assert pred["audio_sha256"] == item["mixed_sha256"]
        assert pred["status"] == "PASS"
        assert pred["speaker_count"] == 2
        assert pred["speaker_count_supplied"]
        assert pred["expected_speaker_count"] == 2
        assert pred["exclusive_overlaps"] == 0
        assert not pred["reserved_cases_used"]

        duration = float(item["duration_seconds"])

        assert math.isclose(
            duration,
            pred["duration_seconds"],
            abs_tol=0.001
        )

        assert {
            row["speaker"]
            for row in ref["utterances"]
        } == {"doctor", "patient"}

        evidence[reference_path.as_posix()] = sha256(
            reference_path
        )

        evidence[prediction_path.as_posix()] = sha256(
            prediction_path
        )

        reference = annotation(
            case, ref["utterances"], duration
        )

        for mode in ("regular", "exclusive"):

            hypothesis = annotation(
                case,
                pred[f"{mode}_segments"],
                duration
            )

            for collar in (0.0, 0.25):

                metrics = score(
                    reference,
                    hypothesis,
                    duration,
                    collar
                )

                row = {
                    "case_id": case,
                    "mode": mode,
                    "collar_seconds": collar,
                    "skip_overlap": False,
                    "audio_seconds": duration,
                    **metrics
                }

                results.append(row)

                print(
                    f"{case} | {mode} | "
                    f"collar={collar} | "
                    f"DER={row['der_percent']:.4f}%"
                )

    pooled = []

    for mode in ("regular", "exclusive"):

        for collar in (0.0, 0.25):

            selected = [
                row for row in results
                if row["mode"] == mode
                and row["collar_seconds"] == collar
            ]

            assert len(selected) == 3

            totals = {
                key: sum(row[key] for row in selected)
                for key in COMPONENTS
            }

            der = (
                100
                * sum(totals[key] for key in COMPONENTS[1:])
                / totals["reference_speaker_seconds"]
            )

            pooled.append({
                "mode": mode,
                "collar_seconds": collar,
                "skip_overlap": False,
                "consultations": len(selected),
                "audio_seconds": sum(
                    row["audio_seconds"]
                    for row in selected
                ),
                **totals,
                "der_percent": der
            })

    assert len(results) == 12
    assert len(pooled) == 4

    for name in (
        "per_case.csv",
        "pooled_summary.csv",
        "verification_v1.json"
    ):

        assert subprocess.run(
            [
                "git", "check-ignore", "-q",
                (OUTPUT / name).as_posix()
            ]
        ).returncode == 0

    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_csv(OUTPUT / "per_case.csv", results)
    write_csv(OUTPUT / "pooled_summary.csv", pooled)

    verification = {
        "model_id": MODEL,
        "revision": REVISION,
        "pyannote_metrics_version": version("pyannote.metrics"),
        "dataset_commit": DATASET_COMMIT,
        "cases": list(CASES),
        "reference_basis": "original nonempty annotated utterance intervals",
        "evaluation_scope": "full recording",
        "speaker_mapping": "optimal permutation per consultation",
        "speaker_count_supplied": True,
        "automatic_semantic_role_identification_evaluated": False,
        "reserved_cases_used": False,
        "api_requests": 0,
        "inference_repeated": False,
        "input_sha256": evidence,
        "output_sha256": {
            name: sha256(OUTPUT / name)
            for name in ("per_case.csv", "pooled_summary.csv")
        }
    }

    with (OUTPUT / "verification_v1.json").open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(verification, file, indent=2)

    print("\nPOOLED RESULTS")

    for row in pooled:

        print(
            f"{row['mode']} | "
            f"collar={row['collar_seconds']} | "
            f"DER={row['der_percent']:.4f}%"
        )

    print("\nConsultations evaluated: 3")
    print("Reserved evaluation cases used: False")
    print("Inference repeated: False")
    print("API requests submitted: 0")
    print("Output:", OUTPUT)

    print("\nPYANNOTE DEVELOPMENT DER EVALUATION: PASS")


if __name__ == "__main__":
    main()
