import csv
import hashlib
import math

from collections import defaultdict
from pathlib import Path


EVALUATION = Path("results/evaluation")

OLD = EVALUATION / "asr_clinical_span_comparison_v1"

ROOT = EVALUATION / "asr_clinical_span_comparison_v3"

FULL = (
    EVALUATION
    / "asr_omi_medical_comparison_v4"
    / "combined_v4"
    / "asr_combined_model_summary_v4.csv"
)

COMMERCIAL_MODELS = {
    "Deepgram_Nova3_Medical",
    "Azure_MAI_Transcribe_2_5",
    "Speechmatics_Oak_1"
}

SUBSET_CASES = {
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
}


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def index_rows(rows):

    indexed = {
        row["model"]: row
        for row in rows
    }

    assert len(indexed) == len(rows)

    return indexed


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_or_verify(path, rows):

    expected = [
        {
            key: str(value)
            for key, value in row.items()
        }
        for row in rows
    ]

    if path.exists():

        existing = read_csv(path)

        assert existing == expected, (
            "Existing output differs from "
            "reconstructed results.",
            str(path)
        )

        print("Existing output verified:", path)

    else:

        with path.open(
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

        print("Created:", path)

    print("SHA256:", sha256(path))


def main():

    historical_path = (
        OLD / "lexical_vs_clinical_comparison_v1.csv"
    )

    clinical_path = (
        ROOT / "clinical_span_model_summary.csv"
    )

    commercial_path = (
        ROOT
        / "commercial_subset_lexical_per_recording.csv"
    )

    historical = read_csv(historical_path)

    clinical = index_rows(
        read_csv(clinical_path)
    )

    commercial = read_csv(commercial_path)

    full_rows = read_csv(FULL)

    full = index_rows(full_rows)

    assert len(historical) == 10
    assert len(clinical) == 13
    assert len(commercial) == 18
    assert len(full) == 13

    assert (
        set(clinical) - {
            row["model"]
            for row in historical
        }
    ) == COMMERCIAL_MODELS

    assert set(full) == set(clinical)

    grouped = defaultdict(list)

    for row in commercial:

        grouped[row["model"]].append(row)

    assert set(grouped) == COMMERCIAL_MODELS

    rows = []

    for previous in historical:

        row = {
            key: value
            for key, value in previous.items()
            if not key.endswith("_rank")
        }

        model = row["model"]

        assert int(row["reference_words"]) == 4647

        assert int(row["correct_clinical_spans"]) == int(
            clinical[model]["correct_spans"]
        )

        rows.append(row)

    for model, group in grouped.items():

        assert len(group) == 6

        assert {
            (row["case_id"], row["speaker"])
            for row in group
        } == {
            (case, speaker)
            for case in SUBSET_CASES
            for speaker in ["doctor", "patient"]
        }

        reference_words = sum(
            int(row["reference_words"])
            for row in group
        )

        word_errors = sum(
            int(row["word_errors"])
            for row in group
        )

        assert reference_words == 4647

        rows.append({
            "model": model,
            "subset_consultations": 3,
            "subset_recordings": 6,
            "reference_words": reference_words,
            "word_errors": word_errors,
            "subset_wer_pct": (
                word_errors / reference_words * 100
            ),
            "clinical_spans": 253,
            "correct_clinical_spans": int(
                clinical[model]["correct_spans"]
            ),
            "csra_pct": float(
                clinical[model]["csra_pct"]
            )
        })

    assert len(rows) == 13

    for row in rows:

        assert int(row["subset_consultations"]) == 3
        assert int(row["subset_recordings"]) == 6
        assert int(row["clinical_spans"]) == 253

        assert math.isclose(
            float(row["csra_pct"]),
            int(row["correct_clinical_spans"]) / 253 * 100,
            abs_tol=1e-8
        )

        assert math.isclose(
            float(row["subset_wer_pct"]),
            int(row["word_errors"]) / 4647 * 100,
            abs_tol=1e-8
        )

        row["clinical_rank"] = 1 + sum(
            float(other["csra_pct"]) > float(row["csra_pct"])
            for other in rows
        )

        row["subset_wer_rank"] = 1 + sum(
            float(other["subset_wer_pct"]) < float(row["subset_wer_pct"])
            for other in rows
        )

    rows.sort(
        key=lambda row: float(row["csra_pct"]),
        reverse=True
    )

    subset_path = (
        ROOT / "lexical_vs_clinical_comparison_v3.csv"
    )

    write_or_verify(subset_path, rows)

    subset = index_rows(rows)

    integrated = []

    for source in full_rows:

        model = source["model"]

        clinical_row = subset[model]

        assert int(source["recordings"]) == 24

        assert int(source["omi_wer_reference"]) == 16474
        assert int(source["omi_mwer_reference"]) == 797
        assert int(source["omi_drug_reference"]) == 42
        assert int(source["omi_dose_reference"]) == 10

        row = dict(source)

        additional = {
            "development_consultations": 12,
            "subset_consultations": 3,
            "subset_recordings": 6,
            "subset_reference_words": int(
                clinical_row["reference_words"]
            ),
            "subset_word_errors": int(
                clinical_row["word_errors"]
            ),
            "subset_wer_pct": float(
                clinical_row["subset_wer_pct"]
            ),
            "subset_wer_rank": int(
                clinical_row["subset_wer_rank"]
            ),
            "clinical_spans": 253,
            "correct_clinical_spans": int(
                clinical_row["correct_clinical_spans"]
            ),
            "incorrect_clinical_spans": (
                253 - int(
                    clinical_row["correct_clinical_spans"]
                )
            ),
            "csra_pct": float(
                clinical_row["csra_pct"]
            ),
            "clinical_rank": int(
                clinical_row["clinical_rank"]
            )
        }

        assert not set(row).intersection(additional)

        row.update(additional)

        integrated.append(row)

    assert len(integrated) == 13

    previous_root = EVALUATION / "asr_clinical_span_comparison_v2"
    previous_integrated = index_rows(read_csv(
        previous_root / "asr_integrated_development_summary_v1.csv"
    ))
    assert len(previous_integrated) == 12
    for row in integrated:
        if row["model"] == "Speechmatics_Oak_1":
            continue
        prev = previous_integrated[row["model"]]
        assert set(prev) == set(row)
        for key, value in row.items():
            if key.endswith("_rank"):
                continue
            if key in {"model", "display_name"}:
                assert value == prev[key]
            else:
                assert math.isclose(float(value), float(prev[key]), rel_tol=0, abs_tol=1e-8), (row["model"], key)
    print("Historical integrated metrics: 12/12 PASS (ranks recomputed)")

    integrated_path = (
        ROOT / "asr_integrated_development_summary_v2.csv"
    )

    write_or_verify(
        integrated_path,
        integrated
    )

    print("\nINPUT EVIDENCE")

    for path in [
        historical_path,
        clinical_path,
        commercial_path,
        FULL
    ]:

        print(path.name, "|", sha256(path))

    print("\nINTEGRATED DEVELOPMENT BENCHMARK")

    for row in integrated:

        print(
            f'{row["model"]:32s}'
            f' WER: {float(row["project_wer"]):6.2f}%'
            f' M-WER: {float(row["omi_mwer"]):6.2f}%'
            f' CSRA: {float(row["csra_pct"]):6.2f}%'
        )

    print("\nModels: 13")
    print("Full development consultations: 12")
    print("Full recordings per model: 24")
    print("Clinical subset consultations: 3")
    print("Clinical subset recordings per model: 6")
    print("Clinical spans per model: 253")
    print("Clinical span evaluations: 3289")
    print("Full and subset metric scopes preserved.")
    print("ASR inference repeated: False")
    print("API requests submitted: 0")

    print("\nINTEGRATED ASR DEVELOPMENT BENCHMARK: PASS")


if __name__ == "__main__":

    main()
