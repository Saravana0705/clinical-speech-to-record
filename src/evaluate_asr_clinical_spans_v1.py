import csv
import json
import hashlib
import jiwer

from pathlib import Path
from collections import Counter, defaultdict
from importlib.metadata import version

from evaluate_asr_development import (
    DATASET_COMMIT,
    normalize,
    canonicalize
)


assert version("jiwer") == "4.0.0"

ROOT = Path(".")

ASR = ROOT / "results/asr"

FROZEN = (
    ROOT / "results/evaluation/"
    "asr_clinical_reference_review_v1/"
    "clinical_reference_frozen_v1.json"
)

HISTORICAL = (
    ROOT / "results/evaluation/"
    "asr_open_model_comparison_v5/"
    "full_transcript_per_recording.csv"
)

OUTPUT = (
    ROOT / "results/evaluation/"
    "asr_clinical_span_comparison_v1"
)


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


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_csv(name, rows):

    assert rows

    with (OUTPUT / name).open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


assert sha256(
    ROOT / "src/evaluate_asr_development.py"
) == (
    "ee7a0dab90a097b6889deFD74BAEA49A9B"
    "4C07D819D642E65151B78D361C4B22"
).lower()

frozen = read_json(FROZEN)

assert frozen["clinical_span_count"] == 253
assert frozen["human_approved_changes"] == 70
assert frozen["recording_count"] == 6
assert frozen["reserved_evaluation_cases_used"] is False

assert frozen["dataset_commit"] == DATASET_COMMIT

cases = frozen["selected_cases"]

assert set(cases) == {
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
}


with HISTORICAL.open(
    encoding="utf-8-sig",
    newline=""
) as file:

    historical = {
        (
            row["model"],
            row["case_id"],
            row["speaker"]
        ): row

        for row in csv.DictReader(file)

        if row["case_id"] in cases
    }

assert len(historical) == 60


def load_hypothesis(model, experiment, case, role):

    if model == "Canary_Qwen_2_5B":

        path = (
            ASR / experiment / "recordings"
            / case / f"{role}.json"
        )

        data = read_json(path)

        assert data["case_id"] == case
        assert data["role"] == role

        text = data["transcription"]

    else:

        path = (
            ASR / experiment / case
            / "asr_transcript.json"
        )

        data = read_json(path)

        assert data["case_id"] == case

        assert data["dataset_commit"] == (
            DATASET_COMMIT
        )

        text = " ".join(
            word["text"]
            for segment in data["roles"][role]["segments"]
            for word in segment.get("words", [])
        )

    return canonicalize(normalize(text)), path


span_rows = []
regression_rows = []


for model, experiment in MODELS.items():

    print("\nScoring:", model)

    for recording in frozen["recordings"]:

        case = recording["case_id"]
        role = recording["speaker"]

        ref_tokens = recording["reference_tokens"]

        reference = " ".join(ref_tokens)

        hypothesis, source_path = load_hypothesis(
            model,
            experiment,
            case,
            role
        )

        alignment = jiwer.process_words(
            reference,
            hypothesis
        )

        character_alignment = jiwer.process_characters(
            "".join(reference.split()),
            "".join(hypothesis.split())
        )

        expected = historical[(model, case, role)]

        # Confirm identical lexical evaluation using
        # all historical edit counts for this recording.

        assert len(ref_tokens) == int(
            expected["reference_words"]
        )

        for name in [
            "substitutions",
            "deletions",
            "insertions"
        ]:

            assert getattr(alignment, name) == int(
                expected[name]
            ), (model, case, role, name)

            assert getattr(
                character_alignment,
                name
            ) == int(
                expected["character_" + name]
            ), (model, case, role, "character_" + name)

        regression_rows.append({
            "model": model,
            "case_id": case,
            "speaker": role,
            "historical_edit_count_regression": "PASS",
            "asr_path": source_path.as_posix(),
            "asr_sha256": sha256(source_path)
        })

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

            span_rows.append({
                "model": model,
                "case_id": case,
                "speaker": role,
                "span_id": span["span_id"],
                "row_id": span["row_id"],
                "category": span["category"],
                "reference_phrase": (
                    span["reference_phrase"]
                ),
                "reference_token_count": end - start,
                "substituted_reference_tokens": (
                    substitutions
                ),
                "deleted_reference_tokens": deletions,
                "internal_insertions": (
                    internal_insertions
                ),
                "correct": int(correct)
            })

    print("Historical scoring regression: PASS")


assert len(regression_rows) == 60

assert len(span_rows) == 253 * 10


def summarize(group):

    total = len(group)

    correct = sum(row["correct"] for row in group)

    return {
        "clinical_spans": total,
        "correct_spans": correct,
        "incorrect_spans": total - correct,
        "csra_pct": 100 * correct / total,
        "substitution_affected_spans": sum(
            row["substituted_reference_tokens"] > 0
            for row in group
        ),
        "deletion_affected_spans": sum(
            row["deleted_reference_tokens"] > 0
            for row in group
        ),
        "internal_insertion_affected_spans": sum(
            row["internal_insertions"] > 0
            for row in group
        )
    }


groups_model = defaultdict(list)
groups_category = defaultdict(list)
groups_speaker = defaultdict(list)
groups_case = defaultdict(list)

for row in span_rows:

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


model_summary = [
    {
        "model": model,
        **summarize(group)
    }
    for model, group in groups_model.items()
]

model_summary.sort(
    key=lambda row: row["csra_pct"],
    reverse=True
)

assert all(
    row["clinical_spans"] == 253
    for row in model_summary
)

category_summary = [
    {
        "model": model,
        "category": category,
        **summarize(group)
    }
    for (model, category), group
    in groups_category.items()
]

speaker_summary = [
    {
        "model": model,
        "speaker": speaker,
        **summarize(group)
    }
    for (model, speaker), group
    in groups_speaker.items()
]

case_summary = [
    {
        "model": model,
        "case_id": case,
        **summarize(group)
    }
    for (model, case), group
    in groups_case.items()
]

assert len(model_summary) == 10
assert len(category_summary) == 120
assert len(speaker_summary) == 20
assert len(case_summary) == 30


OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

write_csv(
    "clinical_span_per_item.csv",
    span_rows
)

write_csv(
    "clinical_span_model_summary.csv",
    model_summary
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
    "historical_scoring_regression.csv",
    regression_rows
)

report = {
    "experiment_id": "asr_clinical_span_comparison_v1",
    "metric": "Clinical Span Recognition Accuracy",
    "metric_type": "Project-defined lexical span accuracy",
    "clinical_reference_sha256": sha256(FROZEN),
    "selected_cases": cases,
    "clinical_spans_per_model": 253,
    "models": 10,
    "span_evaluations": len(span_rows),
    "historical_regression_passes": len(regression_rows),
    "reserved_evaluation_cases_used": False,
    "model_summary": model_summary
}

(OUTPUT / "clinical_span_evaluation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nCLINICAL SPAN RECOGNITION RESULTS")

for row in model_summary:

    print(
        f'{row["model"]:30} '
        f'CSRA: {row["csra_pct"]:7.2f}% '
        f'({row["correct_spans"]}/253)'
    )

print("\nModels evaluated:", len(model_summary))
print("Clinical spans per model: 253")
print("Total span evaluations:", len(span_rows))
print("Historical regression passes:", len(regression_rows))
print("Reserved evaluation cases used: False")

print("\nCLINICAL ASR EVALUATION: PASS")