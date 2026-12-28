import argparse
import hashlib
import json

from collections import Counter
from pathlib import Path


PRED_ROOT = Path(
    "results/asr/cohere_pyannote_role_attribution_dev_v1"
)

ALIGN_ROOT = Path(
    "results/asr/cohere_pyannote_alignment_dev_v1"
)

DIAR_ROOT = Path(
    "results/asr/speaker_attribution_mixed_dev_v1"
    "/pyannote_full_v1"
)

REF_ROOT = Path("data/processed/primock57")

OUTPUT = Path(
    "results/evaluation/"
    "cohere_pyannote_role_attribution_dev_v1"
)

CASES = {
    "day1_consultation07": "development",
    "day2_consultation07": "pilot",
    "day3_consultation06": "pilot",
}

REFERENCE_HASHES = {
    "day1_consultation07":
        "08626390fe0bd76b743d86813aaf2e8cee015bf480d3626f90bc0219e5f8f906",
    "day2_consultation07":
        "0a9579f80a10d05ee95fd1849883534c3cf01d41e52fbf161550756309d35379",
    "day3_consultation06":
        "c5616be01a458b3a07b21010e2a67fa538a73066b35f6be5bc0c0555fced5076",
}

ROLES = ("doctor", "patient")
MODES = ("exclusive", "regular")

MIN_REFERENCE_COVERAGE = 0.5
EPSILON = 0.000001


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(data, file, indent=2)


def percent(numerator, denominator):

    if denominator == 0:

        return None

    return 100 * numerator / denominator


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals):

        assert start < end

        if merged and start <= merged[-1][1]:

            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end)
            )

        else:

            merged.append((start, end))

    return merged


def intersection_duration(first, second):

    return sum(
        max(
            0.0,
            min(a_end, b_end) - max(a_start, b_start)
        )
        for a_start, a_end in first
        for b_start, b_end in second
    )


def reference_role(start, end, intervals):

    overlaps = {
        role: intersection_duration(
            [(start, end)],
            intervals[role]
        )
        for role in ROLES
    }

    active = [
        role
        for role in ROLES
        if overlaps[role] > EPSILON
    ]

    if not active:

        return None, "outside_reference"

    if len(active) > 1:

        return None, "ambiguous_reference_overlap"

    role = active[0]

    coverage = overlaps[role] / (end - start)

    if coverage < MIN_REFERENCE_COVERAGE:

        return None, "insufficient_reference_coverage"

    return role, "evaluable"


def oracle_mapping(segments, reference):

    speakers = sorted({
        segment["speaker"]
        for segment in segments
    })

    assert len(speakers) == 2

    predicted_intervals = {
        speaker: merge_intervals([
            (
                segment["start_seconds"],
                segment["end_seconds"]
            )
            for segment in segments
            if segment["speaker"] == speaker
        ])
        for speaker in speakers
    }

    overlap_matrix = {
        speaker: {
            role: intersection_duration(
                predicted_intervals[speaker],
                reference[role]
            )
            for role in ROLES
        }
        for speaker in speakers
    }

    first, second = speakers

    option_a = (
        overlap_matrix[first]["doctor"]
        + overlap_matrix[second]["patient"]
    )

    option_b = (
        overlap_matrix[first]["patient"]
        + overlap_matrix[second]["doctor"]
    )

    if abs(option_a - option_b) <= EPSILON:

        mapping = None

    elif option_a > option_b:

        mapping = {
            first: "doctor",
            second: "patient"
        }

    else:

        mapping = {
            first: "patient",
            second: "doctor"
        }

    return mapping, overlap_matrix, abs(
        option_a - option_b
    )


def mapping_status(predicted, oracle):

    if oracle is None:

        return "ORACLE_AMBIGUOUS"

    if any(
        predicted.get(speaker) == "UNKNOWN"
        for speaker in oracle
    ):

        return "ABSTAINED"

    if all(
        predicted.get(speaker) == role
        for speaker, role in oracle.items()
    ):

        return "CORRECT"

    return "INCORRECT"


def add_metrics(counts):

    counts = dict(counts)

    eligible = counts["evaluable"]

    correct = counts["correct"]

    incorrect = counts["incorrect"]

    unknown = counts["unknown"]

    known = correct + incorrect

    assert eligible == correct + incorrect + unknown

    counts["known_predictions"] = known

    counts["overall_agreement_percent"] = percent(
        correct, eligible
    )

    counts["known_role_agreement_percent"] = percent(
        correct, known
    )

    counts["known_role_coverage_percent"] = percent(
        known, eligible
    )

    counts["reference_evaluable_percent"] = percent(
        eligible, counts["word_entries"]
    )

    return counts


def empty_counts():

    return Counter({
        "word_entries": 0,
        "evaluable": 0,
        "outside_reference": 0,
        "ambiguous_reference_overlap": 0,
        "insufficient_reference_coverage": 0,
        "correct": 0,
        "incorrect": 0,
        "unknown": 0
    })


def offline_tests():

    reference = {
        "doctor": [(0, 2)],
        "patient": [(2, 4)]
    }

    assert reference_role(
        0.5, 1, reference
    ) == ("doctor", "evaluable")

    assert reference_role(
        1.5, 2.5, reference
    ) == (
        None,
        "ambiguous_reference_overlap"
    )

    assert reference_role(
        4, 5, reference
    ) == (None, "outside_reference")

    assert reference_role(
        3.9, 5, reference
    ) == (
        None,
        "insufficient_reference_coverage"
    )

    segments = [
        {
            "speaker": "A",
            "start_seconds": 0,
            "end_seconds": 2
        },
        {
            "speaker": "B",
            "start_seconds": 2,
            "end_seconds": 4
        }
    ]

    mapping, _, _ = oracle_mapping(
        segments, reference
    )

    assert mapping == {
        "A": "doctor",
        "B": "patient"
    }

    assert mapping_status(
        mapping, mapping
    ) == "CORRECT"

    print("Offline role evaluation fixtures: PASS")


def verify_prediction_freeze():

    freeze = read_json(
        PRED_ROOT / "prediction_freeze_v1.json"
    )

    manifest_path = (
        PRED_ROOT / "evidence_sha256.json"
    )

    assert sha256(manifest_path) == (
        freeze["evidence_manifest_sha256"]
    )

    assert sha256(Path(
        "src/identify_speaker_roles_development_v1.py"
    )) == freeze["script_sha256"]

    for name, expected in freeze[
        "evidence_files"
    ].items():

        assert sha256(
            PRED_ROOT / name
        ) == expected

    assert freeze[
        "ground_truth_roles_used_in_prediction"
    ] is False

    assert freeze["reserved_cases_used"] is False

    print("Frozen role predictions: PASS")


def process_case(case, split):

    reference_path = (
        REF_ROOT / split
        / f"{case}_reference_transcript.json"
    )

    assert sha256(reference_path) == (
        REFERENCE_HASHES[case]
    )

    reference_data = read_json(reference_path)

    prediction_path = PRED_ROOT / f"{case}.json"

    prediction = read_json(prediction_path)

    alignment_path = ALIGN_ROOT / f"{case}.json"

    alignment = read_json(alignment_path)

    diar_path = DIAR_ROOT / f"{case}.json"

    diar = read_json(diar_path)

    assert sha256(alignment_path) == (
        prediction["alignment_evidence_sha256"]
    )

    assert sha256(diar_path) == (
        alignment["diarization_native_sha256"]
    )

    assert prediction["audio_sha256"] == (
        diar["audio_sha256"]
    )

    assert reference_data["case_id"] == case
    assert prediction["case_id"] == case
    assert diar["case_id"] == case

    assert prediction["ground_truth_roles_used"] is False

    utterances = [
        item
        for item in reference_data["utterances"]
        if item["text"].strip()
    ]

    reference = {
        role: merge_intervals([
            (
                float(item["start_seconds"]),
                float(item["end_seconds"])
            )
            for item in utterances
            if item["speaker"].strip().lower() == role
        ])
        for role in ROLES
    }

    assert all(reference.values())

    words = prediction["words"]

    assert len(words) == len(alignment["words"])

    predicted_mapping = prediction[
        "summary"
    ]["role_mapping"]

    result = {
        "case_id": case,
        "reference_sha256": sha256(reference_path),
        "prediction_sha256": sha256(prediction_path),
        "word_entries": len(words),
        "reference_utterances": len(utterances),
        "predicted_mapping": predicted_mapping,
        "modes": {},
    }

    reference_labels = [
        reference_role(
            word["start_seconds"],
            word["end_seconds"],
            reference
        )
        for word in words
    ]

    for mode in MODES:

        oracle, matrix, margin = oracle_mapping(
            diar[f"{mode}_segments"],
            reference
        )

        counts = empty_counts()

        confusion = {
            role: {
                "doctor": 0,
                "patient": 0,
                "UNKNOWN": 0
            }
            for role in ROLES
        }

        for word, (truth, reason) in zip(
            words, reference_labels
        ):

            counts["word_entries"] += 1
            counts[reason] += 1

            if truth is None:

                continue

            predicted = word["predicted_roles"][mode]

            assert predicted in (
                "doctor", "patient", "UNKNOWN"
            )

            confusion[truth][predicted] += 1

            if predicted == "UNKNOWN":

                counts["unknown"] += 1

            elif predicted == truth:

                counts["correct"] += 1

            else:

                counts["incorrect"] += 1

        assert counts["word_entries"] == (
            counts["evaluable"]
            + counts["outside_reference"]
            + counts["ambiguous_reference_overlap"]
            + counts["insufficient_reference_coverage"]
        )

        result["modes"][mode] = {
            "reference_derived_mapping": oracle,
            "mapping_status": mapping_status(
                predicted_mapping, oracle
            ),
            "reference_overlap_matrix_seconds": matrix,
            "oracle_mapping_margin_seconds": margin,
            "temporal_role_agreement": add_metrics(counts),
            "confusion_matrix": confusion,
        }

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    if args.execute and OUTPUT.exists():

        raise FileExistsError(
            "Evaluation output already exists."
        )

    offline_tests()

    verify_prediction_freeze()

    results = [
        process_case(case, split)
        for case, split in CASES.items()
    ]

    assert sum(
        row["word_entries"]
        for row in results
    ) == 4598

    pooled = {}

    for mode in MODES:

        counts = empty_counts()

        mapping_counts = Counter()

        confusion = {
            role: Counter()
            for role in ROLES
        }

        for row in results:

            entry = row["modes"][mode]

            mapping_counts[entry["mapping_status"]] += 1

            metrics = entry["temporal_role_agreement"]

            for key in counts:

                counts[key] += metrics[key]

            for role in ROLES:

                confusion[role].update(
                    entry["confusion_matrix"][role]
                )

        correct = mapping_counts["CORRECT"]

        attempted = (
            correct + mapping_counts["INCORRECT"]
        )

        evaluable_cases = (
            attempted + mapping_counts["ABSTAINED"]
        )

        pooled[mode] = {
            "mapping_status_counts": dict(mapping_counts),
            "mapping_accuracy_all_evaluable_cases_percent":
                percent(correct, evaluable_cases),
            "mapping_accuracy_attempted_cases_percent":
                percent(correct, attempted),
            "temporal_role_agreement": add_metrics(counts),
            "confusion_matrix": {
                role: dict(confusion[role])
                for role in ROLES
            },
        }

    overall = {
        "experiment_id": (
            "cohere_pyannote_role_attribution_evaluation_v1"
        ),
        "consultations": len(results),
        "word_entries": 4598,
        "reference_utterances": sum(
            row["reference_utterances"]
            for row in results
        ),
        "primary_mode": "exclusive",
        "minimum_reference_coverage":
            MIN_REFERENCE_COVERAGE,
        "reference_timing_granularity": "utterance",
        "reference_mapping_method":
            "maximum_total_temporal_overlap",
        "unknown_counted_as_unsuccessful": True,
        "predictions_modified": False,
        "reserved_cases_used": False,
        "pooled": pooled,
        "recording_results": results,
    }

    print(json.dumps(overall, indent=2))

    verify_prediction_freeze()

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("Files created: 0")
        return

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    write_json(
        OUTPUT / "evaluation_summary_v1.json",
        overall
    )

    write_json(
        OUTPUT / "evidence_sha256.json",
        {
            "evaluation_summary_v1.json": sha256(
                OUTPUT / "evaluation_summary_v1.json"
            )
        }
    )

    print("\nOutput:", OUTPUT)
    print("Existing predictions modified: False")
    print("API requests submitted: 0")

    print("\nSPEAKER ROLE ATTRIBUTION EVALUATION: PASS")


if __name__ == "__main__":

    main()
