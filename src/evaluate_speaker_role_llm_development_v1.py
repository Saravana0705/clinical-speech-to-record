import argparse
import hashlib
import json

from collections import Counter
from pathlib import Path


ASR = Path("results/asr")
EVAL = Path("results/evaluation")

LLM = ASR / "cohere_pyannote_llm_role_attribution_dev_v1"
RULE = ASR / "cohere_pyannote_role_attribution_dev_v1"
ALIGN = ASR / "cohere_pyannote_alignment_dev_v1"

ROLE_EVAL = EVAL / "cohere_pyannote_role_attribution_dev_v1"

WER_EVAL = EVAL / (
    "cohere_pyannote_role_constrained_wer_dev_v1"
)

OUTPUT = EVAL / (
    "cohere_pyannote_llm_role_attribution_dev_v1"
)

REF_ROOT = Path("data/processed/primock57")

CASES = {
    "day1_consultation07": "development",
    "day2_consultation07": "pilot",
    "day3_consultation06": "pilot"
}

ROLES = ["doctor", "patient"]
LABELS = ROLES + ["UNKNOWN"]
MODES = ["exclusive", "regular"]

EPSILON = 0.000001
MIN_COVERAGE = 0.5


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_files(root, manifest):

    for name, expected in manifest.items():

        assert sha256(root / name) == expected, name


def verified_summary(root, name):

    manifest = read_json(
        root / "evidence_sha256.json"
    )

    verify_files(root, manifest)

    assert name in manifest

    return read_json(root / name)


def verify_llm():

    freeze = read_json(
        LLM / "prediction_freeze_v1.json"
    )

    assert (
        freeze["reference_evaluation_performed"]
        is False
    )

    verify_files(
        LLM, freeze["evidence_sha256"]
    )

    inputs = read_json(
        LLM / "input_freeze_v1.json"
    )

    assert inputs["reserved_cases_used"] is False

    assert (
        inputs["reference_transcripts_supplied"]
        is False
    )

    assert (
        inputs["rule_based_predictions_supplied"]
        is False
    )

    assert inputs["script_sha256"] == sha256(
        Path(
            "src/identify_speaker_roles_llm_development_v1.py"
        )
    )

    verify_files(
        ALIGN, inputs["source_hashes"]
    )

    verify_files(
        LLM / "requests",
        inputs["request_hashes"]
    )

    summary = read_json(
        LLM / "llm_role_summary_v1.json"
    )

    assert summary["consultations"] == 3
    assert summary["reserved_cases_used"] is False
    assert summary["external_api_requests"] == 0

    return summary


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals):

        if merged and start <= merged[-1][1]:

            merged[-1][1] = max(
                merged[-1][1], end
            )

        else:

            merged.append([start, end])

    return merged


def load_reference(case, expected_hash):

    path = (
        REF_ROOT
        / CASES[case]
        / f"{case}_reference_transcript.json"
    )

    assert sha256(path) == expected_hash

    data = read_json(path)

    intervals = {
        role: [] for role in ROLES
    }

    utterances = 0

    for row in data["utterances"]:

        if not row["text"].strip():
            continue

        role = row["speaker"].strip().lower()

        assert role in ROLES

        start = float(row["start_seconds"])
        end = float(row["end_seconds"])

        assert end > start

        intervals[role].append((start, end))

        utterances += 1

    return {
        role: merge_intervals(values)
        for role, values in intervals.items()
    }, utterances


def overlap(start, end, intervals):

    return sum(
        max(
            0.0,
            min(end, right) - max(start, left)
        )
        for left, right in intervals
    )


def percent(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def temporal_score(words, intervals, mode):

    counts = {
        "word_entries": len(words),
        "evaluable": 0,
        "outside_reference": 0,
        "ambiguous_reference_overlap": 0,
        "insufficient_reference_coverage": 0,
        "correct": 0,
        "incorrect": 0,
        "unknown": 0
    }

    confusion = {
        role: {
            label: 0 for label in LABELS
        }
        for role in ROLES
    }

    for word in words:

        start = word["start_seconds"]
        end = word["end_seconds"]

        assert end > start

        overlaps = {
            role: overlap(
                start, end, intervals[role]
            )
            for role in ROLES
        }

        active = [
            role for role in ROLES
            if overlaps[role] > EPSILON
        ]

        if not active:

            counts["outside_reference"] += 1
            continue

        if len(active) > 1:

            counts["ambiguous_reference_overlap"] += 1
            continue

        role = active[0]

        if (
            overlaps[role] / (end - start)
            < MIN_COVERAGE
        ):

            counts["insufficient_reference_coverage"] += 1
            continue

        prediction = word["predicted_roles"][mode]

        assert prediction in LABELS

        counts["evaluable"] += 1

        confusion[role][prediction] += 1

        if prediction == "UNKNOWN":

            counts["unknown"] += 1

        elif prediction == role:

            counts["correct"] += 1

        else:

            counts["incorrect"] += 1

    assert (
        counts["correct"]
        + counts["incorrect"]
        + counts["unknown"]
        == counts["evaluable"]
    )

    return counts, confusion


def add_metrics(counts):

    known = counts["correct"] + counts["incorrect"]

    return {
        **counts,
        "known_predictions": known,
        "overall_agreement_percent": percent(
            counts["correct"], counts["evaluable"]
        ),
        "known_role_agreement_percent": percent(
            counts["correct"], known
        ),
        "known_role_coverage_percent": percent(
            known, counts["evaluable"]
        ),
        "reference_evaluable_percent": percent(
            counts["evaluable"], counts["word_entries"]
        )
    }


def compare_source(words, alignment):

    assert len(words) == len(alignment)

    for word, original in zip(words, alignment):

        assert {
            key: value
            for key, value in word.items()
            if key != "predicted_roles"
        } == original


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    llm_summary = verify_llm()

    print("LLM frozen evidence: PASS")

    rule_freeze = read_json(
        RULE / "prediction_freeze_v1.json"
    )

    verify_files(
        RULE, rule_freeze["evidence_files"]
    )

    original = verified_summary(
        ROLE_EVAL,
        "evaluation_summary_v1.json"
    )

    original_wer = verified_summary(
        WER_EVAL,
        "role_constrained_wer_summary_v1.json"
    )

    assert original["minimum_reference_coverage"] == 0.5
    assert original["reserved_cases_used"] is False
    assert original_wer["reserved_cases_used"] is False

    baseline_cases = {
        row["case_id"]: row
        for row in original["recording_results"]
    }

    wer_cases = {
        row["case_id"]: row
        for row in original_wer["recording_results"]
    }

    assert set(baseline_cases) == set(CASES)
    assert set(wer_cases) == set(CASES)

    results = []

    for case in CASES:

        baseline = baseline_cases[case]

        intervals, utterances = load_reference(
            case, baseline["reference_sha256"]
        )

        assert (
            utterances
            == baseline["reference_utterances"]
        )

        alignment = read_json(
            ALIGN / f"{case}.json"
        )["words"]

        rule_words = read_json(
            RULE / f"{case}.json"
        )["words"]

        prediction_file = (
            LLM / "predictions" / f"{case}.json"
        )

        prediction = read_json(prediction_file)

        llm_words = prediction["words"]

        compare_source(rule_words, alignment)
        compare_source(llm_words, alignment)

        assert prediction["source_sha256"] == sha256(
            ALIGN / f"{case}.json"
        )

        mapping = prediction["summary"]["role_mapping"]

        row = {
            "case_id": case,
            "role_mapping": mapping,
            "runtime_seconds": (
                prediction["summary"]["runtime_seconds"]
            ),
            "prediction_sha256": sha256(prediction_file),
            "reference_sha256": baseline["reference_sha256"],
            "modes": {}
        }

        for mode in MODES:

            old = baseline["modes"][mode]

            old_counts, old_confusion = temporal_score(
                rule_words, intervals, mode
            )

            for key, value in old_counts.items():

                assert (
                    value
                    == old["temporal_role_agreement"][key]
                ), (case, mode, key)

            assert old_confusion == old["confusion_matrix"]

            print(
                case, "|", mode,
                "| Baseline reproduction: PASS"
            )

            counts, confusion = temporal_score(
                llm_words, intervals, mode
            )

            oracle = old["reference_derived_mapping"]

            if all(
                value == "UNKNOWN"
                for value in mapping.values()
            ):

                status = "ABSTAINED"

            elif mapping == oracle:

                status = "CORRECT"

            else:

                status = "INCORRECT"

            # Verify that every LLM word-role assignment
            # matches the previously scored diagnostic
            # reference-derived condition.

            equivalent = all(
                word["predicted_roles"][mode]
                == oracle.get(
                    word["assignments"][mode]["speaker"],
                    "UNKNOWN"
                )
                for word in llm_words
            )

            assert equivalent, (
                case,
                mode,
                "Fresh role-constrained WER scoring required."
            )

            matches = [
                item
                for item in wer_cases[case]["results"]
                if item["mode"] == mode
                and item["condition"] == "reference_derived"
            ]

            assert len(matches) == 1

            row["modes"][mode] = {
                "mapping_status": status,
                "reference_derived_mapping": oracle,
                "temporal_role_agreement": add_metrics(counts),
                "confusion_matrix": confusion,
                "role_constrained_wer": {
                    "source": (
                        "verified_equivalent_existing_diagnostic"
                    ),
                    "counts": matches[0]["counts"],
                    "wer_percent": (
                        matches[0]["role_constrained_wer_percent"]
                    )
                }
            }

        results.append(row)

    pooled = {}

    count_fields = [
        "word_entries",
        "evaluable",
        "outside_reference",
        "ambiguous_reference_overlap",
        "insufficient_reference_coverage",
        "correct",
        "incorrect",
        "unknown"
    ]

    for mode in MODES:

        entries = [
            row["modes"][mode] for row in results
        ]

        counts = {
            key: sum(
                row["temporal_role_agreement"][key]
                for row in entries
            )
            for key in count_fields
        }

        assert counts["word_entries"] == 4598

        assert (
            counts["evaluable"]
            == original["pooled"][mode]
            ["temporal_role_agreement"]["evaluable"]
        )

        confusion = {
            role: {
                label: sum(
                    row["confusion_matrix"][role][label]
                    for row in entries
                )
                for label in LABELS
            }
            for role in ROLES
        }

        mapping_counts = Counter(
            row["mapping_status"]
            for row in entries
        )

        wer_counts = Counter()

        for row in entries:

            wer_counts.update(
                row["role_constrained_wer"]["counts"]
            )

        pooled[mode] = {
            "mapping_status_counts": dict(mapping_counts),
            "mapping_accuracy_percent": percent(
                mapping_counts["CORRECT"], len(entries)
            ),
            "temporal_role_agreement": add_metrics(counts),
            "confusion_matrix": confusion,
            "role_constrained_wer_counts": dict(wer_counts),
            "role_constrained_wer_percent": percent(
                wer_counts["word_errors"],
                wer_counts["reference_words"]
            ),
            "semantic_role_coverage_percent": (
                llm_summary["pooled"][mode]
                ["semantic_role_coverage_percent"]
            )
        }

    overall = {
        "experiment_id": (
            "cohere_pyannote_llm_role_evaluation_dev_v1"
        ),
        "consultations": len(results),
        "primary_mode": "exclusive",
        "baseline_reproduction": "PASS",
        "wer_method": (
            "reuse_only_after_exact_word_role_equivalence"
        ),
        "rule_baseline_summary_sha256": sha256(
            ROLE_EVAL / "evaluation_summary_v1.json"
        ),
        "wer_baseline_summary_sha256": sha256(
            WER_EVAL / "role_constrained_wer_summary_v1.json"
        ),
        "total_llm_runtime_seconds": (
            llm_summary["total_runtime_seconds"]
        ),
        "reference_timing_granularity": "utterance",
        "predictions_modified": False,
        "reserved_cases_used": False,
        "pooled": pooled,
        "recording_results": results
    }

    verify_llm()

    print(json.dumps(overall, indent=2))

    if not args.execute:

        print("\nFiles created: 0")
        print("DRY RUN: PASS")
        return

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    path = OUTPUT / "evaluation_summary_v1.json"

    with path.open("x", encoding="utf-8") as file:

        json.dump(overall, file, indent=2)

    with (
        OUTPUT / "evidence_sha256.json"
    ).open("x", encoding="utf-8") as file:

        json.dump(
            {path.name: sha256(path)},
            file,
            indent=2
        )

    print("\nBaseline reproduction: PASS")
    print("Frozen LLM predictions: PASS")
    print("New model inference: False")
    print("External API requests: 0")
    print("\nLLM ROLE ATTRIBUTION EVALUATION: PASS")


if __name__ == "__main__":
    main()
