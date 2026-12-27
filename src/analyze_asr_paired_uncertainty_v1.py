"""Exploratory paired consultation-level ASR bootstrap."""

import csv
import json
import random
import hashlib
import math
import jiwer

from pathlib import Path
from importlib.metadata import version

from evaluate_asr_development import (
    normalize,
    canonicalize
)


ROOT = Path("results/evaluation")

OMI = ROOT / "asr_omi_medical_comparison_v1"

OUTPUT = ROOT / "asr_paired_uncertainty_v1"

BASELINE = "B0_Whisper_small_en"
LEADER = "O18_Cohere_Transcribe_2"

ITERATIONS = 20000
SEED = 20261227

input_hashes = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected=None):

    actual = sha256(path)

    if expected is not None:
        assert actual == expected, str(path)

    input_hashes[path.as_posix()] = actual


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_jsonl(path, field):

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    assert len(rows) == 24
    assert len({row["id"] for row in rows}) == 24

    return {
        row["id"]: row[field]
        for row in rows
    }


def percentile(values, probability):

    ordered = sorted(values)

    position = probability * (len(ordered) - 1)

    lower = math.floor(position)
    upper = math.ceil(position)

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


def write_csv(path, rows):

    with path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    assert not OUTPUT.exists(), (
        "Preserve existing analysis output."
    )

    split_path = Path(
        "configs/primock57_split_v1.json"
    )

    verify(split_path)

    split = read_json(split_path)

    cases = sorted(split["development"])
    reserved = set(split["evaluation_reserved"])

    assert len(cases) == len(set(cases)) == 12
    assert len(reserved) == 45
    assert not set(cases) & reserved

    expected_ids = {
        f"{case}_{speaker}"
        for case in cases
        for speaker in ["doctor", "patient"]
    }

    assert len(expected_ids) == 24

    refs_path = OMI / "inputs/refs.jsonl"

    verify(
        refs_path,
        "9f968df98b89993dce7efc329b6d700e099857e8a370532784fce7f8faa91cc5"
    )

    refs = read_jsonl(refs_path, "reference")

    assert set(refs) == expected_ids

    manifest_path = OMI / "omi_input_manifest_v1.json"

    verify(manifest_path)

    manifest = read_json(manifest_path)

    assert len(manifest["models"]) == 10

    assert (
        manifest["reserved_evaluation_cases_used"]
        is False
    )

    for name, digest in manifest["export_sha256"].items():

        verify(OMI / "inputs" / name, digest)

    predictions = {}

    for model in manifest["models"]:

        path = OMI / "inputs" / f"{model}.jsonl"

        verify(path)

        predictions[model] = read_jsonl(
            path,
            "prediction"
        )

    api_models = {
        "Deepgram_Nova3_Medical": (
            "asr_deepgram_development_v1",
            "f8438525269b8205980fb5ee975b24a528ab4d601d35c48ba7ae346123bfd094"
        ),
        "Azure_MAI_Transcribe_2_5": (
            "asr_azure_development_v1",
            "493ca04841cafdb66425f85cfcaf35f5182b48b50c6c92a1327bbb2d652b4986"
        ),
        "Speechmatics_Oak_1": (
            "asr_speechmatics_development_v1",
            "4888297736f0c69d147ce6353bff5816bb77541330f30ac7a3e79825bee2a7d2"
        )
    }

    for model, (folder, digest) in api_models.items():

        path = ROOT / folder / "omi_inputs" / f"{model}.jsonl"

        verify(path, digest)

        predictions[model] = read_jsonl(
            path,
            "prediction"
        )

    assert len(predictions) == 13

    historical_path = (
        ROOT
        / "asr_speechmatics_development_v1"
        / "asr_13_model_lexical_comparison_v1.csv"
    )

    verify(
        historical_path,
        "1acf5bad997c706562c47e12af448aaf3357be7dd045d7a776878e4f4e1bbbff"
    )

    with historical_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        historical = {
            row["model"]: row
            for row in csv.DictReader(file)
        }

    assert set(historical) == set(predictions)

    normalized_refs = {
        key: canonicalize(normalize(value))
        for key, value in refs.items()
    }

    counts = {}
    case_rows = []
    pooled_rows = []

    for model, hypotheses in predictions.items():

        assert set(hypotheses) == expected_ids

        counts[model] = []

        for case in cases:

            n = s = d = i = 0

            for speaker in ["doctor", "patient"]:

                key = f"{case}_{speaker}"

                ref = normalized_refs[key]

                hyp = canonicalize(
                    normalize(hypotheses[key])
                )

                result = jiwer.process_words(
                    ref,
                    hyp
                )

                n += (
                    result.hits
                    + result.substitutions
                    + result.deletions
                )

                s += result.substitutions
                d += result.deletions
                i += result.insertions

            errors = s + d + i

            assert n > 0

            row = {
                "model": model,
                "case_id": case,
                "reference_words": n,
                "substitutions": s,
                "deletions": d,
                "insertions": i,
                "word_errors": errors,
                "wer_pct": 100 * errors / n
            }

            case_rows.append(row)

            counts[model].append(row)

        fields = [
            "reference_words",
            "substitutions",
            "deletions",
            "insertions",
            "word_errors"
        ]

        total = {
            field: sum(
                row[field]
                for row in counts[model]
            )
            for field in fields
        }

        assert total["reference_words"] == 16446

        for field in fields:

            assert total[field] == int(
                historical[model][field]
            ), (model, field)

        wer = (
            100 * total["word_errors"]
            / total["reference_words"]
        )

        assert math.isclose(
            wer,
            float(historical[model]["wer_pct"]),
            abs_tol=0.000001
        )

        pooled_rows.append({
            "model": model,
            **total,
            "wer_pct": wer
        })

        print(
            model,
            "| Pooled WER:",
            round(wer, 4),
            "% | Historical regression: PASS"
        )

    assert len(case_rows) == 156

    pooled = {
        row["model"]: row["wer_pct"]
        for row in pooled_rows
    }

    assert BASELINE in pooled
    assert LEADER in pooled

    denominators = [
        row["reference_words"]
        for row in counts[BASELINE]
    ]

    for model in counts:

        assert [
            row["reference_words"]
            for row in counts[model]
        ] == denominators

    print("\nFrozen lexical regression: PASS")

    rng = random.Random(SEED)

    samples = [
        [
            rng.randrange(len(cases))
            for _ in cases
        ]
        for _ in range(ITERATIONS)
    ]

    # Identical resampled consultation sets for all models.

    sample_denominators = [
        sum(denominators[j] for j in sample)
        for sample in samples
    ]

    bootstrap = {}

    for model in counts:

        errors = [
            row["word_errors"]
            for row in counts[model]
        ]

        bootstrap[model] = [
            100 * sum(errors[j] for j in sample) / n
            for sample, n in zip(
                samples,
                sample_denominators
            )
        ]

    comparisons = []

    for comparator in [BASELINE, LEADER]:

        for model in sorted(
            pooled,
            key=pooled.get
        ):

            if model == comparator:
                continue

            differences = [
                candidate - comparison
                for candidate, comparison in zip(
                    bootstrap[model],
                    bootstrap[comparator]
                )
            ]

            lower = percentile(differences, 0.025)
            upper = percentile(differences, 0.975)

            paired_errors = [
                a["word_errors"] - b["word_errors"]
                for a, b in zip(
                    counts[model],
                    counts[comparator]
                )
            ]

            comparisons.append({
                "model": model,
                "comparator": comparator,
                "model_wer_pct": pooled[model],
                "comparator_wer_pct": pooled[comparator],
                "difference_pp": (
                    pooled[model] - pooled[comparator]
                ),
                "bootstrap_lower_pp": lower,
                "bootstrap_upper_pp": upper,
                "interval_contains_zero": (
                    lower <= 0 <= upper
                ),
                "consultations_better": sum(
                    x < 0 for x in paired_errors
                ),
                "consultations_equal": sum(
                    x == 0 for x in paired_errors
                ),
                "consultations_worse": sum(
                    x > 0 for x in paired_errors
                ),
                "consultations": len(cases),
                "bootstrap_iterations": ITERATIONS
            })

    assert len(comparisons) == 24

    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_csv(
        OUTPUT / "per_consultation_wer_v1.csv",
        case_rows
    )

    write_csv(
        OUTPUT / "pooled_wer_v1.csv",
        sorted(
            pooled_rows,
            key=lambda row: row["wer_pct"]
        )
    )

    write_csv(
        OUTPUT / "paired_wer_bootstrap_v1.csv",
        comparisons
    )

    evidence = {
        "status": "PASS",
        "models": 13,
        "consultations": 12,
        "recordings": 24,
        "reference_words": 16446,
        "per_consultation_rows": 156,
        "paired_comparisons": 24,
        "bootstrap_iterations": ITERATIONS,
        "seed": SEED,
        "interval": "95% percentile bootstrap",
        "resampling_unit": "consultation",
        "difference_definition": "candidate minus comparator",
        "interpretation": "exploratory development analysis",
        "jiwer_version": version("jiwer"),
        "reserved_evaluation_cases_used": False,
        "api_requests_submitted": 0,
        "new_model_inference": False,
        "input_sha256": input_hashes,
        "script_sha256": sha256(
            Path(__file__)
        ),
        "output_sha256": {
            path.name: sha256(path)
            for path in sorted(OUTPUT.glob("*.csv"))
        }
    }

    with (
        OUTPUT / "verification_v1.json"
    ).open("x", encoding="utf-8") as file:

        json.dump(evidence, file, indent=2)

    for comparator in [BASELINE, LEADER]:

        print("\nCOMPARATOR:", comparator)

        for row in comparisons:

            if row["comparator"] != comparator:
                continue

            print(
                row["model"],
                "| Difference:",
                round(row["difference_pp"], 3),
                "pp | 95% interval:",
                (
                    round(row["bootstrap_lower_pp"], 3),
                    round(row["bootstrap_upper_pp"], 3)
                ),
                "| Better/equal/worse:",
                row["consultations_better"],
                row["consultations_equal"],
                row["consultations_worse"]
            )

    print("\nModels:", len(predictions))
    print("Consultations:", len(cases))
    print("Paired comparisons:", len(comparisons))
    print("Reserved evaluation cases used: False")
    print("API requests submitted: 0")
    print("New model inference: False")

    print("\nPAIRED ASR UNCERTAINTY ANALYSIS: PASS")


if __name__ == "__main__":
    main()
