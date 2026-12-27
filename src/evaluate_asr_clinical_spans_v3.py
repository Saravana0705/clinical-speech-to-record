"""Extend the frozen clinical span benchmark to Speechmatics."""

import csv
import json
import hashlib
import jiwer

from pathlib import Path
from collections import Counter, defaultdict
from importlib.metadata import version

from evaluate_asr_development import (
    normalize,
    canonicalize
)


assert version("jiwer") == "4.0.0"

EVALUATION = Path("results/evaluation")

OLD = EVALUATION / "asr_clinical_span_comparison_v2"

OUTPUT = EVALUATION / "asr_clinical_span_comparison_v3"

FROZEN = (
    EVALUATION
    / "asr_clinical_reference_review_v1"
    / "clinical_reference_frozen_v1.json"
)

OMI = EVALUATION / "asr_omi_medical_comparison_v1"

PREDICTIONS = {
    "Speechmatics_Oak_1": EVALUATION / "asr_speechmatics_development_v1/omi_inputs/Speechmatics_Oak_1.jsonl"
}

EXPECTED_HASHES = {
    "Speechmatics_Oak_1": "4888297736f0c69d147ce6353bff5816bb77541330f30ac7a3e79825bee2a7d2"
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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

    return {row["id"]: row for row in rows}


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_csv(name, rows):

    assert rows

    with (OUTPUT / name).open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):

    total = len(rows)

    correct = sum(
        int(row["correct"])
        for row in rows
    )

    return {
        "clinical_spans": total,
        "correct_spans": correct,
        "incorrect_spans": total - correct,
        "csra_pct": 100 * correct / total,
        "substitution_affected_spans": sum(
            int(row["substituted_reference_tokens"]) > 0
            for row in rows
        ),
        "deletion_affected_spans": sum(
            int(row["deleted_reference_tokens"]) > 0
            for row in rows
        ),
        "internal_insertion_affected_spans": sum(
            int(row["internal_insertions"]) > 0
            for row in rows
        )
    }


def score_recording(model, recording, prediction):

    case = recording["case_id"]
    role = recording["speaker"]

    ref_tokens = recording["reference_tokens"]

    reference = " ".join(ref_tokens)

    hypothesis = canonicalize(
        normalize(prediction)
    )

    alignment = jiwer.process_words(
        reference,
        hypothesis
    )

    token_status = {}
    insertions = []

    for operation in alignment.alignments[0]:

        kind = operation.type

        if kind == "insert":

            insertions.append((
                operation.ref_start_idx,
                operation.hyp_end_idx
                - operation.hyp_start_idx
            ))

        else:

            assert kind in {
                "equal",
                "substitute",
                "delete"
            }

            for index in range(
                operation.ref_start_idx,
                operation.ref_end_idx
            ):

                assert index not in token_status

                token_status[index] = kind

    assert len(token_status) == len(ref_tokens)

    rows = []

    for span in recording["clinical_spans"]:

        start = span["start_token"]
        end = span["end_token_exclusive"]

        assert 0 <= start < end <= len(ref_tokens)

        assert ref_tokens[start:end] == (
            span["normalized_tokens"]
        )

        statuses = Counter(
            token_status[index]
            for index in range(start, end)
        )

        internal_insertions = sum(
            count
            for position, count in insertions
            if start < position < end
        )

        substitutions = statuses["substitute"]
        deletions = statuses["delete"]

        correct = (
            substitutions == 0
            and deletions == 0
            and internal_insertions == 0
        )

        rows.append({
            "model": model,
            "case_id": case,
            "speaker": role,
            "span_id": span["span_id"],
            "row_id": span["row_id"],
            "category": span["category"],
            "reference_phrase": span["reference_phrase"],
            "reference_token_count": end - start,
            "substituted_reference_tokens": substitutions,
            "deleted_reference_tokens": deletions,
            "internal_insertions": internal_insertions,
            "correct": int(correct)
        })

    lexical = {
        "model": model,
        "case_id": case,
        "speaker": role,
        "reference_words": len(ref_tokens),
        "substitutions": alignment.substitutions,
        "deletions": alignment.deletions,
        "insertions": alignment.insertions,
        "word_errors": (
            alignment.substitutions
            + alignment.deletions
            + alignment.insertions
        )
    }

    return rows, lexical


def main():

    assert not OUTPUT.exists()

    old_report = read_json(
        OLD / "clinical_span_evaluation.json"
    )

    assert old_report["models"] == 12
    assert old_report["span_evaluations"] == 3036

    assert sha256(FROZEN) == (
        old_report["clinical_reference_sha256"]
    )

    frozen = read_json(FROZEN)

    assert frozen["clinical_span_count"] == 253
    assert frozen["human_approved_changes"] == 70
    assert frozen["recording_count"] == 6

    assert frozen[
        "reserved_evaluation_cases_used"
    ] is False

    original_path = (
        OLD / "clinical_span_per_item.csv"
    )

    historical = read_csv(original_path)

    assert len(historical) == 3036

    old_summary = {
        row["model"]: row
        for row in read_csv(
            OLD / "clinical_span_model_summary.csv"
        )
    }

    assert len(old_summary) == 12

    references_path = OMI / "inputs/refs.jsonl"

    assert sha256(references_path) == (
        "9f968df98b89993dce7efc329b6d700e099857e8a370532784fce7f8faa91cc5"
    )

    references = read_jsonl(references_path)

    for recording in frozen["recordings"]:

        recording_id = (
            f'{recording["case_id"]}_'
            f'{recording["speaker"]}'
        )

        normalized_reference = canonicalize(
            normalize(
                references[recording_id]["reference"]
            )
        )

        assert normalized_reference.split() == (
            recording["reference_tokens"]
        ), recording_id

    verification = read_json(EVALUATION / "asr_speechmatics_development_v1/lexical_verification_v1.json")
    assert verification["models"] == 13
    assert verification["historical_model_regressions"] == 12
    assert verification["reserved_evaluation_cases_used"] is False
    assert verification["reference_sha256"] == sha256(references_path)
    assert verification["speechmatics_prediction_sha256"] == EXPECTED_HASHES["Speechmatics_Oak_1"]
    print("Frozen reference alignment: PASS")

    new_rows = []

    new_lexical = []

    for model, path in PREDICTIONS.items():

        assert sha256(path) == EXPECTED_HASHES[model]

        predictions = read_jsonl(path)

        model_rows = []

        for recording in frozen["recordings"]:

            recording_id = (
                f'{recording["case_id"]}_'
                f'{recording["speaker"]}'
            )

            rows, lexical = score_recording(
                model,
                recording,
                predictions[recording_id]["prediction"]
            )

            model_rows.extend(rows)
            new_lexical.append(lexical)

        assert len(model_rows) == 253

        new_rows.extend(model_rows)

        print(
            model,
            "| Clinical spans:",
            len(model_rows),
            "| PASS"
        )

    assert len(new_rows) == 253
    assert len(new_lexical) == 6

    previous_lexical = read_csv(OLD / "commercial_subset_lexical_per_recording.csv")
    assert len(previous_lexical) == 12
    assert {row["model"] for row in previous_lexical} == {
        "Azure_MAI_Transcribe_2_5", "Deepgram_Nova3_Medical"
    }
    combined_lexical = previous_lexical + new_lexical
    assert len(combined_lexical) == 18

    combined = historical + new_rows

    assert len(combined) == 3289

    groups_model = defaultdict(list)
    groups_category = defaultdict(list)
    groups_speaker = defaultdict(list)
    groups_case = defaultdict(list)

    for row in combined:

        model = row["model"]

        groups_model[model].append(row)

        groups_category[
            (model, row["category"])
        ].append(row)

        groups_speaker[
            (model, row["speaker"])
        ].append(row)

        groups_case[
            (model, row["case_id"])
        ].append(row)

    assert len(groups_model) == 13

    summary = []

    for model, rows in groups_model.items():

        assert len(rows) == 253

        result = {
            "model": model,
            **summarize(rows)
        }

        if model in old_summary:

            previous = old_summary[model]

            for field, value in result.items():

                assert str(value) == previous[field], (
                    model,
                    field,
                    value,
                    previous[field]
                )

        summary.append(result)

    summary.sort(
        key=lambda row: row["csra_pct"],
        reverse=True
    )

    category_summary = [
        {
            "model": model,
            "category": category,
            **summarize(rows)
        }
        for (model, category), rows
        in groups_category.items()
    ]

    speaker_summary = [
        {
            "model": model,
            "speaker": speaker,
            **summarize(rows)
        }
        for (model, speaker), rows
        in groups_speaker.items()
    ]

    case_summary = [
        {
            "model": model,
            "case_id": case,
            **summarize(rows)
        }
        for (model, case), rows
        in groups_case.items()
    ]

    assert len(category_summary) == 156
    assert len(speaker_summary) == 26
    assert len(case_summary) == 39

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    write_csv(
        "clinical_span_per_item.csv",
        combined
    )

    write_csv(
        "clinical_span_model_summary.csv",
        summary
    )

    write_csv(
        "clinical_span_category_summary.csv",
        category_summary
    )

    write_csv(
        "clinical_span_speaker_summary.csv",
        speaker_summary
    )

    write_csv(
        "clinical_span_consultation_summary.csv",
        case_summary
    )

    write_csv(
        "commercial_subset_lexical_per_recording.csv",
        combined_lexical
    )

    saved = read_csv(
        OUTPUT / "clinical_span_per_item.csv"
    )

    assert saved[:3036] == historical

    report = {
        "experiment_id": (
            "asr_clinical_span_comparison_v3"
        ),
        "parent_experiment": (
            "asr_clinical_span_comparison_v2"
        ),
        "metric": (
            "Clinical Span Recognition Accuracy"
        ),
        "metric_type": (
            "Project-defined lexical span accuracy"
        ),
        "clinical_reference_sha256": sha256(FROZEN),
        "reference_sha256": sha256(references_path),
        "selected_cases": frozen["selected_cases"],
        "historical_model_summary_regressions": 12,
        "historical_span_results_preserved": 3036,
        "historical_span_csv_sha256": sha256(original_path),
        "new_span_evaluations": 253,
        "clinical_spans_per_model": 253,
        "models": 13,
        "span_evaluations": 3289,
        "prediction_sha256": {**old_report["prediction_sha256"], **EXPECTED_HASHES},
        "reserved_evaluation_cases_used": False,
        "api_requests_submitted": 0,
        "model_summary": summary
    }

    (OUTPUT / "clinical_span_evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nTHIRTEEN-MODEL CLINICAL SPAN RESULTS\n")

    for row in summary:

        print(
            f'{row["model"]:32s}'
            f' CSRA: {row["csra_pct"]:7.2f}%'
            f' ({row["correct_spans"]}/253)'
        )

    print("\nHistorical model summaries: 12/12 PASS")
    print("Historical span results preserved: 3036/3036")
    print("New span evaluations: 253")
    print("Total span evaluations: 3289")
    print("Models evaluated: 13")
    print("API requests submitted: 0")
    print("Reserved evaluation cases used: False")

    print("\nCLINICAL SPAN EVALUATION V3: PASS")


if __name__ == "__main__":

    main()
