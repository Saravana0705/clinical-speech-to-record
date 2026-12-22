"""Evaluate Canary-Qwen on the frozen full-transcript protocol."""

import csv
import json
import re
import math
from pathlib import Path
from importlib.metadata import version

import jiwer

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path,
    asr_path,
    normalize,
    canonicalize,
    read,
    sha
)


ROOT = Path(__file__).resolve().parents[1]

EVIDENCE = (
    ROOT / "results/asr/"
    "canary_qwen_development_execution_v1"
)

OUTPUT = (
    ROOT / "results/evaluation/"
    "asr_canary_qwen_development_v1"
)

MODEL = "Canary_Qwen_2_5B"

EXPERIMENT = (
    "canary_qwen_2_5b_gpu_fp32_chunked_dev_v1"
)

MODEL_ID = "nvidia/canary-qwen-2.5b"

REVISION = (
    "b1469e1bba1cfe140205529c79c434ca47180960"
)

SCORER_HASH = (
    "ee7a0dab90a097b6889defd74baea49a9b"
    "4c07d819d642e65151b78d361c4b22"
)

EXPECTED_WORDS = 16446
EXPECTED_CHARACTERS = 64522

ROLES = ("doctor", "patient")

COUNT_FIELDS = [
    "reference_words",
    "substitutions",
    "deletions",
    "insertions",
    "word_errors",
    "reference_characters",
    "character_substitutions",
    "character_deletions",
    "character_insertions",
    "character_errors"
]

EXPECTED_BASELINE_COUNTS = (
    16446, 783, 1614, 271, 2668,
    64522, 1220, 4885, 1182, 7287
)


def clean_reference(text):

    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:

        text = text.replace(marker, " ")

    remaining = re.findall(r"<[^>]+>", text)

    if remaining:

        raise ValueError(
            f"Unexpected reference markers: {remaining}"
        )

    return text


def normalized(text):

    return canonicalize(normalize(text))


def no_whitespace(text):

    return "".join(text.split())


def score_pair(ref, hyp):

    assert ref.strip()

    w = jiwer.process_words(ref, hyp)

    c = jiwer.process_characters(
        no_whitespace(ref),
        no_whitespace(hyp)
    )

    ref_words = (
        w.hits + w.substitutions + w.deletions
    )

    word_errors = (
        w.substitutions
        + w.deletions
        + w.insertions
    )

    ref_chars = (
        c.hits + c.substitutions + c.deletions
    )

    char_errors = (
        c.substitutions
        + c.deletions
        + c.insertions
    )

    assert ref_words == len(ref.split())
    assert ref_chars == len(no_whitespace(ref))

    return {
        "reference_words": ref_words,
        "substitutions": w.substitutions,
        "deletions": w.deletions,
        "insertions": w.insertions,
        "word_errors": word_errors,
        "wer_pct": 100 * word_errors / ref_words,
        "reference_characters": ref_chars,
        "character_substitutions": c.substitutions,
        "character_deletions": c.deletions,
        "character_insertions": c.insertions,
        "character_errors": char_errors,
        "cer_pct": 100 * char_errors / ref_chars
    }


def aggregate(group):

    assert group

    result = {
        field: sum(row[field] for row in group)
        for field in COUNT_FIELDS
    }

    result["wer_pct"] = (
        100 * result["word_errors"]
        / result["reference_words"]
    )

    result["cer_pct"] = (
        100 * result["character_errors"]
        / result["reference_characters"]
    )

    return result


def write_csv(path, records):

    assert records

    with path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    assert version("jiwer") == "4.0.0"

    scorer_path = (
        ROOT / "src/evaluate_asr_development.py"
    )

    assert sha(scorer_path) == SCORER_HASH

    assert not OUTPUT.exists(), (
        f"Preserve existing evaluation folder: {OUTPUT}"
    )

    split = read(
        ROOT / "configs/primock57_split_v1.json"
    )

    cases = list(DEVELOPMENT)

    assert split["dataset_commit"] == DATASET_COMMIT

    assert len(cases) == 12

    assert set(cases) == set(split["development"])

    assert len(split["evaluation_reserved"]) == 45

    assert not (
        set(cases) & set(split["evaluation_reserved"])
    )

    evidence_manifest_path = (
        EVIDENCE /
        "canary_qwen_development_execution_manifest_v1.json"
    )

    evidence_manifest = read(evidence_manifest_path)

    assert evidence_manifest["experiment_id"] == EXPERIMENT

    assert evidence_manifest["model_id"] == MODEL_ID

    assert evidence_manifest["revision"] == REVISION

    assert evidence_manifest["dataset_commit"] == DATASET_COMMIT

    assert evidence_manifest["development_cases"] == 12

    assert evidence_manifest["recordings"] == 24

    assert evidence_manifest["completed_chunks"] == 420

    assert evidence_manifest["excluded_recordings"] == 0

    assert evidence_manifest[
        "manual_transcript_corrections"
    ] == 0

    assert evidence_manifest[
        "generation_truncation_flags"
    ] == 1

    assert evidence_manifest[
        "word_timestamps_available"
    ] is False

    assert evidence_manifest[
        "reserved_evaluation_cases_used"
    ] is False

    assert evidence_manifest[
        "full_development_benchmark_completed"
    ] is True

    # Frozen historical reference and baseline identities.

    historical_path = (
        ROOT / "results/evaluation/"
        "asr_development_clear_intervals_spelling_v2/"
        "development_wer_report.json"
    )

    historical = read(historical_path)

    assert historical["jiwer_version"] == "4.0.0"

    historical_inputs = {
        item["case_id"]: item
        for item in historical["inputs"]
    }

    assert len(historical_inputs) == 12

    assert set(historical_inputs) == set(cases)

    print("Frozen scorer: PASS")
    print("Development split: PASS")
    print("Evidence identity: PASS")

    rows = []
    baseline_rows = []
    inputs = []
    anomaly_locations = []

    for case in cases:

        rp = reference_path(ROOT, case)

        bp = asr_path(ROOT, case)

        reference = read(rp)

        baseline = read(bp)

        assert reference["case_id"] == case

        assert baseline["case_id"] == case

        assert reference["dataset_commit"] == DATASET_COMMIT

        assert baseline["dataset_commit"] == DATASET_COMMIT

        old = historical_inputs[case]

        assert sha(rp) == old["reference_sha256"]

        assert sha(bp) == old["asr_sha256"]

        assert {
            u["speaker"]
            for u in reference["utterances"]
        } == set(ROLES)

        for role in ROLES:

            path = (
                EVIDENCE / "recordings" /
                case / f"{role}.json"
            )

            relative_path = (
                path.relative_to(EVIDENCE).as_posix()
            )

            metadata = evidence_manifest[
                "files"
            ][relative_path]

            assert path.stat().st_size == metadata["bytes"]

            assert sha(path) == metadata["sha256"]

            recording = read(path)

            assert recording["case_id"] == case

            assert recording["role"] == role

            assert recording["experiment_id"] == EXPERIMENT

            assert recording["model_id"] == MODEL_ID

            assert recording["revision"] == REVISION

            assert recording["full_audio_coverage"] is True

            assert recording[
                "word_timestamps_available"
            ] is False

            # Confirm identical audio for each model.

            baseline_role = baseline["roles"][role]

            assert recording["audio_sha256"] == (
                baseline_role["audio_sha256"]
            )

            assert math.isclose(
                recording["audio_duration_seconds"],
                baseline_role["audio_duration_seconds"],
                rel_tol=0,
                abs_tol=0.001
            )

            # Reference extraction identical to V4.

            utterances = [
                u
                for u in reference["utterances"]
                if u["speaker"] == role
            ]

            ref = normalized(
                " ".join(
                    clean_reference(u["text"])
                    for u in utterances
                )
            )

            assert ref.strip()

            # Reproduce historical baseline full scoring.

            baseline_words = [
                word["text"]
                for segment in baseline_role["segments"]
                for word in segment.get("words", [])
            ]

            assert baseline_words

            baseline_hyp = normalized(
                " ".join(baseline_words)
            )

            baseline_rows.append({
                "case_id": case,
                "speaker": role,
                **score_pair(ref, baseline_hyp)
            })

            # Canary-Qwen uses raw chronological chunk text.
            # Do not filter by time or remove repetitions.

            chunks = recording["chunks"]

            assert len(chunks) == recording[
                "completed_chunks"
            ]

            raw_text = " ".join(
                chunk["transcription"].strip()
                for chunk in chunks
                if chunk["transcription"].strip()
            )

            assert raw_text == recording["transcription"]

            assert raw_text.strip()

            flagged = [
                chunk
                for chunk in chunks
                if chunk["generation_limit_possible"]
            ]

            for chunk in flagged:

                anomaly_locations.append((
                    case,
                    role,
                    chunk["chunk_index"]
                ))

                assert chunk["returned_token_count"] == 256

                assert chunk["word_count"] == 255

            assert recording["status"] == (
                "REVIEW" if flagged else "PASS"
            )

            hyp = normalized(raw_text)

            scores = score_pair(ref, hyp)

            rows.append({
                "model": MODEL,
                "case_id": case,
                "speaker": role,
                **scores,
                "normalized_hypothesis_words": len(
                    hyp.split()
                ),
                "generation_truncation_flags": len(flagged),
                "recording_quality_status": recording[
                    "status"
                ]
            })

            inputs.append({
                "case_id": case,
                "speaker": role,
                "reference_path": rp.relative_to(
                    ROOT
                ).as_posix(),
                "reference_sha256": sha(rp),
                "baseline_sha256": sha(bp),
                "asr_path": path.relative_to(
                    ROOT
                ).as_posix(),
                "asr_sha256": sha(path),
                "audio_sha256": recording["audio_sha256"]
            })

            print(
                case,
                role,
                f'WER: {scores["wer_pct"]:.2f}%',
                f'CER: {scores["cer_pct"]:.2f}%'
            )

    assert len(rows) == 24
    assert len(baseline_rows) == 24
    assert len(inputs) == 24

    assert anomaly_locations == [
        ("day5_consultation06", "patient", 19)
    ]

    # Historical regression must pass before exporting.

    baseline_summary = aggregate(baseline_rows)

    actual_baseline_counts = tuple(
        baseline_summary[field]
        for field in COUNT_FIELDS
    )

    assert actual_baseline_counts == (
        EXPECTED_BASELINE_COUNTS
    ), actual_baseline_counts

    print("\nHistorical baseline edit-count regression: PASS")

    overall = aggregate(rows)

    assert overall["reference_words"] == EXPECTED_WORDS

    assert overall[
        "reference_characters"
    ] == EXPECTED_CHARACTERS

    overall["model"] = MODEL

    overall["primary_wer_pct"] = None

    overall["primary_cer_pct"] = None

    overall["generation_truncation_flags"] = 1

    overall["full_wer_improvement_vs_baseline_pp"] = (
        baseline_summary["wer_pct"] - overall["wer_pct"]
    )

    overall["full_relative_wer_reduction_pct"] = (
        100
        * overall["full_wer_improvement_vs_baseline_pp"]
        / baseline_summary["wer_pct"]
    )

    per_case = []

    for case in cases:

        group = [
            row for row in rows
            if row["case_id"] == case
        ]

        assert len(group) == 2

        per_case.append({
            "model": MODEL,
            "case_id": case,
            **aggregate(group),
            "generation_truncation_flags": sum(
                row["generation_truncation_flags"]
                for row in group
            )
        })

    per_speaker = []

    for role in ROLES:

        group = [
            row for row in rows
            if row["speaker"] == role
        ]

        assert len(group) == 12

        per_speaker.append({
            "model": MODEL,
            "speaker": role,
            **aggregate(group)
        })

    report = {
        "policy_id": "full_transcript_sensitivity_v1",
        "model": MODEL,
        "experiment_id": EXPERIMENT,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "dataset_commit": DATASET_COMMIT,
        "development_cases": 12,
        "recordings": 24,
        "reserved_cases_scored": False,
        "primary_policy_unchanged": True,
        "primary_clear_interval_evaluation_eligible": False,
        "word_timestamps_available": False,
        "timestamp_filtering": False,
        "reference_policy": (
            "All lexical content with known "
            "annotation markers removed"
        ),
        "hypothesis_policy": (
            "All generated recording text in stored "
            "chronological chunk order, including "
            "confirmed unsupported repetition"
        ),
        "normalization": (
            "Existing normalize and canonicalize functions"
        ),
        "cer_policy": "Whitespace removed",
        "aggregation": (
            "Separate speaker-recording alignment; "
            "pooled edit counts"
        ),
        "jiwer_version": version("jiwer"),
        "scorer_sha256": sha(scorer_path),
        "evaluation_script_sha256": sha(Path(__file__)),
        "evidence_manifest_sha256": sha(
            evidence_manifest_path
        ),
        "historical_reference_report_sha256": sha(
            historical_path
        ),
        "historical_baseline_regression": "PASS",
        "generation_anomalies": [
            {
                "case_id": case,
                "role": role,
                "chunk_index": index
            }
            for case, role, index in anomaly_locations
        ],
        "excluded_recordings": 0,
        "manual_transcript_corrections": 0,
        "inputs": inputs,
        "baseline_summary": baseline_summary,
        "summary": [overall],
        "per_consultation": per_case,
        "per_speaker": per_speaker,
        "runtime": {
            "total_audio_seconds": (
                evidence_manifest["total_audio_seconds"]
            ),
            "total_inference_seconds": (
                evidence_manifest["total_inference_seconds"]
            ),
            "real_time_factor": (
                evidence_manifest["real_time_factor"]
            ),
            "peak_gpu_allocated_gib": (
                evidence_manifest["peak_gpu_allocated_gib"]
            )
        }
    }

    # Export only after every validation succeeds.

    OUTPUT.mkdir(parents=True, exist_ok=False)

    exports = {
        "full_transcript_per_recording.csv": rows,
        "full_transcript_per_consultation.csv": per_case,
        "full_transcript_speaker_summary.csv": per_speaker,
        "full_transcript_model_summary.csv": [overall],
        "baseline_regression_per_recording.csv": baseline_rows
    }

    for filename, records in exports.items():

        write_csv(
            OUTPUT / filename,
            records
        )

        print(filename, len(records), "rows")

    with (
        OUTPUT / "full_transcript_evaluation.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(report, f, indent=2)

    print("\nCANARY-QWEN OVERALL RESULTS:")

    print(json.dumps(overall, indent=2))

    print("\nSPEAKER RESULTS:")

    print(json.dumps(per_speaker, indent=2))

    print("\nCONSULTATIONS BY DESCENDING WER:")

    for row in sorted(
        per_case,
        key=lambda item: item["wer_pct"],
        reverse=True
    ):

        print(
            row["case_id"],
            f'WER: {row["wer_pct"]:.2f}%',
            f'CER: {row["cer_pct"]:.2f}%',
            "Generation anomalies:",
            row["generation_truncation_flags"]
        )

    print("\nHistorical baseline regression: PASS")
    print("Reference words:", overall["reference_words"])
    print("Reference characters:", overall["reference_characters"])
    print("Recordings scored:", len(rows))
    print("Generation anomalies retained: 1")
    print("Reserved evaluation cases used: False")
    print("Output:", OUTPUT)

    print("\nCANARY-QWEN FULL TRANSCRIPT EVALUATION: PASS")


if __name__ == "__main__":

    main()