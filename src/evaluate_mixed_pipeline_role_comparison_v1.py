import argparse
import hashlib
import json
import re

from collections import Counter
from pathlib import Path

import jiwer
import evaluate_asr_development as lexical


OUTPUT = Path(
    "results/evaluation/"
    "mixed_pipeline_role_comparison_dev_v1"
)

AZURE = Path(
    "results/asr/"
    "azure_mai25_hybrid_role_attribution_dev_v1"
)

COHERE_ALIGNMENT = Path(
    "results/asr/cohere_pyannote_alignment_dev_v1"
)

COHERE_HYBRID = Path(
    "results/asr/"
    "cohere_pyannote_hybrid_role_attribution_dev_v1"
)

BASELINE = Path(
    "results/evaluation/"
    "cohere_pyannote_llm_role_attribution_dev_v1"
)

REFERENCE = Path("data/processed/primock57")

CASES = {
    "day1_consultation07": "development",
    "day2_consultation07": "pilot",
    "day3_consultation06": "pilot"
}

REFERENCE_SHA256 = {
    "day1_consultation07": (
        "08626390fe0bd76b743d86813aaf2e8ce"
        "e015bf480d3626f90bc0219e5f8f906"
    ),
    "day2_consultation07": (
        "0a9579f80a10d05ee95fd1849883534c"
        "3cf01d41e52fbf161550756309d35379"
    ),
    "day3_consultation06": (
        "c5616be01a458b3a07b21010e2a67fa5"
        "38a73066b35f6be5bc0c0555fced5076"
    )
}

ROLES = ["doctor", "patient"]
LABELS = ROLES + ["UNKNOWN"]

CONDITIONS = [
    "cohere_hybrid",
    "azure_rule",
    "azure_hybrid",
    "azure_strict"
]

TEMPORAL_KEYS = [
    "word_entries",
    "evaluable",
    "outside_reference",
    "ambiguous_reference_overlap",
    "insufficient_reference_coverage",
    "correct",
    "incorrect",
    "unknown"
]

WER_KEYS = [
    "reference_words",
    "hypothesis_words",
    "hits",
    "substitutions",
    "deletions",
    "insertions",
    "word_errors",
    "unknown_normalized_words",
    "unknown_native_entries"
]


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, value):

    with path.open("x", encoding="utf-8") as file:

        json.dump(value, file, indent=2)


def percent(numerator, denominator):

    if denominator == 0:
        return None

    return numerator / denominator * 100


def verify_manifest(root, evidence):

    for name, expected in evidence.items():

        assert sha256(
            root / name
        ) == expected, name


def verify_sources():

    split = read_json(
        Path("configs/primock57_split_v1.json")
    )

    assert set(CASES) <= set(split["development"])

    assert not set(CASES) & set(
        split["evaluation_reserved"]
    )

    for root in [AZURE, COHERE_HYBRID]:

        freeze = read_json(
            root / "prediction_freeze_v1.json"
        )

        verify_manifest(
            root, freeze["evidence_sha256"]
        )

    for root in [COHERE_ALIGNMENT, BASELINE]:

        verify_manifest(
            root,
            read_json(root / "evidence_sha256.json")
        )

    azure_summary = read_json(
        AZURE / "hybrid_role_summary_v1.json"
    )

    assert azure_summary["reference_transcripts_used"] is False
    assert azure_summary["ground_truth_roles_used"] is False
    assert azure_summary["reserved_cases_used"] is False
    assert azure_summary["external_api_requests"] == 0

    assert sha256(Path(lexical.__file__)) == (
        "ee7a0dab90a097b6889defd74baea49a9"
        "b4c07d819d642e65151b78d361c4b22"
    )

    return {
        "azure_prediction_freeze_sha256": sha256(
            AZURE / "prediction_freeze_v1.json"
        ),
        "cohere_prediction_freeze_sha256": sha256(
            COHERE_HYBRID / "prediction_freeze_v1.json"
        ),
        "cohere_alignment_manifest_sha256": sha256(
            COHERE_ALIGNMENT / "evidence_sha256.json"
        ),
        "cohere_baseline_sha256": sha256(
            BASELINE / "evaluation_summary_v1.json"
        ),
        "normalizer_sha256": sha256(
            Path(lexical.__file__)
        )
    }


def normalize(text):

    return lexical.canonicalize(
        lexical.normalize(text)
    )


def merge_intervals(intervals):

    merged = []

    for start, end in sorted(intervals):

        if not merged or start > merged[-1][1]:

            merged.append([start, end])

        else:

            merged[-1][1] = max(
                merged[-1][1], end
            )

    return merged


def load_reference(case):

    path = (
        REFERENCE / CASES[case]
        / f"{case}_reference_transcript.json"
    )

    assert sha256(path) == REFERENCE_SHA256[case]

    utterances = read_json(path)["utterances"]

    text = {role: [] for role in ROLES}

    intervals = {role: [] for role in ROLES}

    for item in utterances:

        role = str(
            item["speaker"]
        ).strip().lower()

        assert role in ROLES

        original = item["text"]

        assert isinstance(original, str)

        if not original.strip():
            continue

        start = float(item["start_seconds"])
        end = float(item["end_seconds"])

        assert end > start >= 0

        intervals[role].append((start, end))

        cleaned = re.sub(
            r"<[^>]*>", " ", original
        )

        text[role].append(cleaned)

    return {
        "sha256": sha256(path),
        "text": {
            role: normalize(" ".join(text[role]))
            for role in ROLES
        },
        "intervals": {
            role: merge_intervals(intervals[role])
            for role in ROLES
        }
    }


def temporal_reference(word, intervals):

    start = word["start_seconds"]
    end = word["end_seconds"]

    duration = end - start

    assert duration > 0

    overlap = {}

    for role in ROLES:

        overlap[role] = sum(
            max(
                0.0,
                min(end, b) - max(start, a)
            )
            for a, b in intervals[role]
        )

    active = [
        role for role in ROLES
        if overlap[role] > 0
    ]

    if not active:

        return None, "outside_reference"

    if len(active) > 1:

        return None, "ambiguous_reference_overlap"

    role = active[0]

    if overlap[role] / duration < 0.5:

        return None, "insufficient_reference_coverage"

    return role, None


def temporal_metrics(counts):

    counts = dict(counts)

    assert counts["word_entries"] == (
        counts["evaluable"]
        + counts["outside_reference"]
        + counts["ambiguous_reference_overlap"]
        + counts["insufficient_reference_coverage"]
    )

    assert counts["evaluable"] == (
        counts["correct"]
        + counts["incorrect"]
        + counts["unknown"]
    )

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


def evaluate_temporal(words, reference):

    counts = Counter({
        key: 0 for key in TEMPORAL_KEYS
    })

    confusion = {
        role: Counter({
            label: 0 for label in LABELS
        })
        for role in ROLES
    }

    for word in words:

        predicted = word["predicted_role"]

        assert predicted in LABELS

        counts["word_entries"] += 1

        actual, excluded = temporal_reference(
            word, reference["intervals"]
        )

        if excluded:

            counts[excluded] += 1
            continue

        counts["evaluable"] += 1

        confusion[actual][predicted] += 1

        if predicted == "UNKNOWN":

            counts["unknown"] += 1

        elif predicted == actual:

            counts["correct"] += 1

        else:

            counts["incorrect"] += 1

    return {
        "temporal_role_agreement": temporal_metrics(counts),
        "confusion_matrix": {
            role: dict(confusion[role])
            for role in ROLES
        }
    }


def evaluate_wer(words, reference):

    streams = {
        label: [] for label in LABELS
    }

    for word in words:

        streams[word["predicted_role"]].append(
            word["text"]
        )

    unknown = normalize(
        " ".join(streams["UNKNOWN"])
    )

    totals = Counter({
        key: 0 for key in WER_KEYS
    })

    per_role = {}

    for role in ROLES:

        ref = reference["text"][role]

        hyp = normalize(
            " ".join(streams[role])
        )

        alignment = jiwer.process_words(ref, hyp)

        errors = (
            alignment.substitutions
            + alignment.deletions
            + alignment.insertions
        )

        counts = {
            "reference_words": len(ref.split()),
            "hypothesis_words": len(hyp.split()),
            "hits": alignment.hits,
            "substitutions": alignment.substitutions,
            "deletions": alignment.deletions,
            "insertions": alignment.insertions,
            "word_errors": errors
        }

        assert counts["reference_words"] == (
            counts["hits"]
            + counts["substitutions"]
            + counts["deletions"]
        )

        totals.update(counts)

        per_role[role] = {
            **counts,
            "wer_percent": percent(
                errors, counts["reference_words"]
            )
        }

    unknown_words = len(unknown.split())

    totals["unknown_normalized_words"] = unknown_words

    totals["unknown_native_entries"] = len(
        streams["UNKNOWN"]
    )

    totals["hypothesis_words"] += unknown_words
    totals["insertions"] += unknown_words
    totals["word_errors"] += unknown_words

    return {
        "counts": dict(totals),
        "wer_percent": percent(
            totals["word_errors"],
            totals["reference_words"]
        ),
        "per_role": per_role
    }


def load_cohere(case):

    source = read_json(
        COHERE_ALIGNMENT / f"{case}.json"
    )

    hybrid = read_json(
        COHERE_HYBRID / f"{case}.json"
    )

    predictions = {
        row["word_index"]: row["predicted_roles"]["exclusive"]
        for row in hybrid["predictions"]
    }

    assert len(predictions) == len(source["words"])

    words = []

    for word in source["words"]:

        words.append({
            **word,
            "predicted_role": predictions[
                word["word_index"]
            ]
        })

    return words


def load_azure(case, field):

    source = read_json(
        AZURE / "predictions" / f"{case}.json"
    )

    assert source["reference_transcript_used"] is False

    assert source["ground_truth_roles_used"] is False

    assert source["reserved_cases_used"] is False

    return [
        {
            **word,
            "predicted_role": word[field]
        }
        for word in source["words"]
    ]


def evaluate_condition(words, reference):

    known = sum(
        word["predicted_role"] in ROLES
        for word in words
    )

    return {
        **evaluate_temporal(words, reference),
        "role_constrained_wer": evaluate_wer(
            words, reference
        ),
        "all_asr_word_role_coverage_percent": percent(
            known, len(words)
        )
    }


def verify_cohere_baseline(result, previous):

    actual = result["temporal_role_agreement"]

    expected = previous["temporal_role_agreement"]

    for key in TEMPORAL_KEYS:

        assert actual[key] == expected[key], (
            f"Temporal baseline mismatch: {key}: "
            f"{actual[key]} != {expected[key]}"
        )

    for role in ROLES:

        for label in LABELS:

            assert (
                result["confusion_matrix"][role][label]
                == previous["confusion_matrix"][role].get(
                    label, 0
                )
            )

    actual_wer = result[
        "role_constrained_wer"
    ]["counts"]

    expected_wer = previous[
        "role_constrained_wer"
    ]["counts"]

    for key in WER_KEYS:

        assert actual_wer[key] == expected_wer[key], (
            f"WER baseline mismatch: {key}: "
            f"{actual_wer[key]} != {expected_wer[key]}"
        )


def pool_results(rows, condition):

    temporal = Counter({
        key: 0 for key in TEMPORAL_KEYS
    })

    wer = Counter({
        key: 0 for key in WER_KEYS
    })

    confusion = {
        role: Counter({
            label: 0 for label in LABELS
        })
        for role in ROLES
    }

    for row in rows:

        result = row["conditions"][condition]

        for key in TEMPORAL_KEYS:

            temporal[key] += result[
                "temporal_role_agreement"
            ][key]

        wer.update(
            result["role_constrained_wer"]["counts"]
        )

        for role in ROLES:

            confusion[role].update(
                result["confusion_matrix"][role]
            )

    return {
        "temporal_role_agreement": temporal_metrics(
            temporal
        ),
        "role_constrained_wer": {
            "counts": dict(wer),
            "wer_percent": percent(
                wer["word_errors"],
                wer["reference_words"]
            )
        },
        "confusion_matrix": {
            role: dict(confusion[role])
            for role in ROLES
        }
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute", action="store_true"
    )

    args = parser.parse_args()

    assert not OUTPUT.exists()

    evidence = verify_sources()

    previous = read_json(
        BASELINE / "evaluation_summary_v1.json"
    )

    previous_cases = {
        row["case_id"]: row
        for row in previous["recording_results"]
    }

    rows = []

    for case in CASES:

        reference = load_reference(case)

        cohere = evaluate_condition(
            load_cohere(case),
            reference
        )

        verify_cohere_baseline(
            cohere,
            previous_cases[case]["modes"]["exclusive"]
        )

        print(
            case,
            "| Cohere baseline reproduction: PASS"
        )

        conditions = {
            "cohere_hybrid": cohere
        }

        for condition, field in [
            ("azure_rule", "rule_role"),
            ("azure_hybrid", "hybrid_role"),
            ("azure_strict", "strict_two_speaker_role")
        ]:

            conditions[condition] = evaluate_condition(
                load_azure(case, field),
                reference
            )

        rows.append({
            "case_id": case,
            "reference_sha256": reference["sha256"],
            "conditions": conditions
        })

        for condition, result in conditions.items():

            print(
                case,
                "|", condition,
                "| Temporal agreement:",
                result["temporal_role_agreement"][
                    "overall_agreement_percent"
                ],
                "| Role-constrained WER:",
                result["role_constrained_wer"][
                    "wer_percent"
                ]
            )

    pooled = {
        condition: pool_results(rows, condition)
        for condition in CONDITIONS
    }

    for condition in CONDITIONS:

        assert pooled[condition][
            "role_constrained_wer"
        ]["counts"]["reference_words"] == 4647

    assert pooled["cohere_hybrid"][
        "temporal_role_agreement"
    ]["correct"] == 4043

    assert pooled["cohere_hybrid"][
        "role_constrained_wer"
    ]["counts"]["word_errors"] == 751

    assert pooled["azure_hybrid"][
        "temporal_role_agreement"
    ]["word_entries"] == 4728

    summary = {
        "experiment_id":
            "mixed_pipeline_role_comparison_dev_v1",
        "consultations": 3,
        "source_evidence": evidence,
        "baseline_reproduction": "PASS",
        "reference_timing_granularity": "utterance",
        "minimum_reference_coverage": 0.5,
        "ambiguous_reference_overlap_excluded": True,
        "unknown_counted_as_unsuccessful": True,
        "unknown_normalized_words_counted_as_insertions": True,
        "reference_denominator_words": 4647,
        "azure_adapter_policy_post_hoc": True,
        "predictions_modified": False,
        "reserved_cases_used": False,
        "new_model_inference": False,
        "new_api_requests": 0,
        "pooled": pooled,
        "recording_results": rows
    }

    assert verify_sources() == evidence

    print("\nPOOLED RESULTS:")

    print(json.dumps(pooled, indent=2))

    if not args.execute:

        print("\nCOMPARATIVE EVALUATION DRY RUN: PASS")
        print("Files created: 0")

        return

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    path = OUTPUT / "evaluation_summary_v1.json"

    write_json(path, summary)

    write_json(
        OUTPUT / "evidence_sha256.json",
        {path.name: sha256(path)}
    )

    print("\nMIXED PIPELINE ROLE COMPARISON: PASS")


if __name__ == "__main__":

    main()
