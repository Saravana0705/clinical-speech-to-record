import argparse
import hashlib
import json
import re

from pathlib import Path
from collections import Counter
from importlib.metadata import version

import jiwer

from evaluate_asr_development import (
    normalize,
    canonicalize
)

from evaluate_speaker_role_attribution_development_v1 import (
    CASES,
    REFERENCE_HASHES,
    verify_prediction_freeze
)


PRED_ROOT = Path(
    "results/asr/cohere_pyannote_role_attribution_dev_v1"
)

REF_ROOT = Path("data/processed/primock57")

EVALUATION_ROOT = Path(
    "results/evaluation/"
    "cohere_pyannote_role_attribution_dev_v1"
)

OUTPUT = Path(
    "results/evaluation/"
    "cohere_pyannote_role_constrained_wer_dev_v1"
)

ROLES = ("doctor", "patient")

MODES = ("exclusive", "regular")

CONDITIONS = (
    "automatic",
    "reference_derived"
)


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


def normalized(text):

    return canonicalize(normalize(text))


def clean_reference(text):

    return re.sub(
        r"<[^>]*>",
        " ",
        text
    )


def score_stream(ref, hyp):

    assert ref.strip()

    if not hyp.strip():

        return {
            "reference_words": len(ref.split()),
            "hypothesis_words": 0,
            "hits": 0,
            "substitutions": 0,
            "deletions": len(ref.split()),
            "insertions": 0,
            "word_errors": len(ref.split()),
        }

    result = jiwer.process_words(ref, hyp)

    reference_words = (
        result.hits
        + result.substitutions
        + result.deletions
    )

    errors = (
        result.substitutions
        + result.deletions
        + result.insertions
    )

    return {
        "reference_words": reference_words,
        "hypothesis_words": len(hyp.split()),
        "hits": result.hits,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "word_errors": errors,
    }


def score_condition(
    words,
    references,
    mode,
    condition,
    oracle
):

    streams = {
        "doctor": [],
        "patient": [],
        "UNKNOWN": []
    }

    for word in words:

        if condition == "automatic":

            role = word["predicted_roles"][mode]

        else:

            speaker = word["assignments"][mode]["speaker"]

            role = oracle.get(
                speaker,
                "UNKNOWN"
            )

        assert role in streams

        streams[role].append(word["text"])

    assert sum(
        len(items)
        for items in streams.values()
    ) == len(words)

    role_results = {}

    totals = Counter()

    for role in ROLES:

        hypothesis = normalized(
            " ".join(streams[role])
        )

        ref = references[role]

        result = score_stream(
            ref, hypothesis
        )

        totals.update(result)

        result["wer_percent"] = (
            100 * result["word_errors"]
            / result["reference_words"]
        )

        role_results[role] = result

    unknown_text = normalized(
        " ".join(streams["UNKNOWN"])
    )

    unknown_words = len(
        unknown_text.split()
    )

    totals["unknown_normalized_words"] = unknown_words

    totals["unknown_native_entries"] = len(
        streams["UNKNOWN"]
    )

    totals["insertions"] += unknown_words

    totals["word_errors"] += unknown_words

    totals["hypothesis_words"] += unknown_words

    assert totals["word_errors"] == (
        totals["substitutions"]
        + totals["deletions"]
        + totals["insertions"]
    )

    assert totals["hypothesis_words"] == (
        totals["hits"]
        + totals["substitutions"]
        + totals["insertions"]
    )

    assert totals["reference_words"] == (
        totals["hits"]
        + totals["substitutions"]
        + totals["deletions"]
    )

    return {
        "mode": mode,
        "condition": condition,
        "native_word_entries": len(words),
        "counts": dict(totals),
        "role_constrained_wer_percent": (
            100 * totals["word_errors"]
            / totals["reference_words"]
        ),
        "per_role": role_results
    }


def offline_tests():

    exact = score_stream(
        "one two", "one two"
    )

    assert exact["word_errors"] == 0

    deleted = score_stream(
        "one two", ""
    )

    assert deleted["deletions"] == 2

    fixtures = [
        {
            "text": "hello",
            "predicted_roles": {
                "exclusive": "doctor"
            },
            "assignments": {
                "exclusive": {
                    "speaker": "A"
                }
            },
        },
        {
            "text": "yes",
            "predicted_roles": {
                "exclusive": "UNKNOWN"
            },
            "assignments": {
                "exclusive": {
                    "speaker": "B"
                }
            },
        }
    ]

    result = score_condition(
        fixtures,
        {
            "doctor": "hello",
            "patient": "yes"
        },
        "exclusive",
        "automatic",
        {
            "A": "doctor",
            "B": "patient"
        }
    )

    assert result["counts"]["deletions"] == 1

    assert result["counts"]["insertions"] == 1

    assert result["role_constrained_wer_percent"] == 100

    print("Offline role-constrained WER fixtures: PASS")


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

    evaluation_path = (
        EVALUATION_ROOT / "evaluation_summary_v1.json"
    )

    evaluation_manifest = read_json(
        EVALUATION_ROOT / "evidence_sha256.json"
    )

    assert sha256(evaluation_path) == (
        evaluation_manifest[evaluation_path.name]
    )

    evaluation = read_json(evaluation_path)

    evaluated_cases = {
        row["case_id"]: row
        for row in evaluation["recording_results"]
    }

    case_results = []

    for case, split in CASES.items():

        reference_path = (
            REF_ROOT / split
            / f"{case}_reference_transcript.json"
        )

        prediction_path = (
            PRED_ROOT / f"{case}.json"
        )

        assert sha256(reference_path) == (
            REFERENCE_HASHES[case]
        )

        assert sha256(prediction_path) == (
            evaluated_cases[case]["prediction_sha256"]
        )

        reference = read_json(reference_path)

        prediction = read_json(prediction_path)

        assert reference["case_id"] == case
        assert prediction["case_id"] == case

        assert prediction["ground_truth_roles_used"] is False
        assert prediction["reserved_cases_used"] is False

        references = {}

        for role in ROLES:

            references[role] = normalized(
                " ".join(
                    clean_reference(item["text"])
                    for item in reference["utterances"]
                    if (
                        item["speaker"].strip().lower()
                        == role
                    )
                )
            )

            assert references[role].strip()

        output = {
            "case_id": case,
            "reference_sha256": sha256(reference_path),
            "prediction_sha256": sha256(prediction_path),
            "word_entries": len(prediction["words"]),
            "results": []
        }

        for mode in MODES:

            oracle = evaluated_cases[
                case
            ]["modes"][mode][
                "reference_derived_mapping"
            ]

            assert oracle is not None

            for condition in CONDITIONS:

                result = score_condition(
                    prediction["words"],
                    references,
                    mode,
                    condition,
                    oracle
                )

                output["results"].append(result)

        case_results.append(output)

    assert sum(
        case["word_entries"]
        for case in case_results
    ) == 4598

    pooled = []

    for mode in MODES:

        for condition in CONDITIONS:

            counts = Counter()

            for case in case_results:

                selected = [
                    result
                    for result in case["results"]
                    if (
                        result["mode"] == mode
                        and result["condition"] == condition
                    )
                ]

                assert len(selected) == 1

                counts.update(
                    selected[0]["counts"]
                )

            pooled.append({
                "mode": mode,
                "condition": condition,
                "counts": dict(counts),
                "role_constrained_wer_percent": (
                    100 * counts["word_errors"]
                    / counts["reference_words"]
                ),
            })

    assert len({
        result["counts"]["reference_words"]
        for result in pooled
    }) == 1

    summary = {
        "experiment_id": (
            "cohere_pyannote_role_constrained_wer_dev_v1"
        ),
        "consultations": len(case_results),
        "native_word_entries": 4598,
        "normalization": (
            "evaluate_asr_development."
            "canonicalize(normalize(text))"
        ),
        "normalizer_sha256": sha256(
            Path("src/evaluate_asr_development.py")
        ),
        "jiwer_version": version("jiwer"),
        "reference_policy": (
            "all available lexical content; "
            "angle-bracket annotation markers removed"
        ),
        "reference_order": (
            "original annotation order within role"
        ),
        "hypothesis_order": (
            "original ASR word order within predicted role"
        ),
        "unknown_words_counted_as_insertions": True,
        "reference_derived_condition_diagnostic_only": True,
        "predictions_modified": False,
        "reserved_cases_used": False,
        "pooled": pooled,
        "recording_results": case_results,
    }

    print(json.dumps(summary, indent=2))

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
        OUTPUT / "role_constrained_wer_summary_v1.json",
        summary
    )

    write_json(
        OUTPUT / "evidence_sha256.json",
        {
            "role_constrained_wer_summary_v1.json":
                sha256(
                    OUTPUT
                    / "role_constrained_wer_summary_v1.json"
                )
        }
    )

    print("\nOutput:", OUTPUT)
    print("Existing predictions modified: False")
    print("API requests submitted: 0")

    print("\nROLE-CONSTRAINED WER EVALUATION: PASS")


if __name__ == "__main__":

    main()
