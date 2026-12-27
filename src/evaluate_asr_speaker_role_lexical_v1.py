"""Evaluate transcription accuracy by known speaker role.

This is not automatic speaker identification or diarization.
"""

import csv
import json
import hashlib
import math
import jiwer

from pathlib import Path

from evaluate_asr_development import (
    normalize,
    canonicalize
)


ROOT = Path("results/evaluation")

SOURCE = ROOT / "asr_paired_uncertainty_v1"

OUTPUT = ROOT / "asr_speaker_role_lexical_v1"


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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
    assert len({r["id"] for r in rows}) == 24

    return {
        r["id"]: canonicalize(
            normalize(r[field])
        )
        for r in rows
    }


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

    assert not OUTPUT.exists()

    evidence = read_json(
        SOURCE / "verification_v1.json"
    )

    assert evidence["status"] == "PASS"

    assert (
        evidence["reserved_evaluation_cases_used"]
        is False
    )

    for name, digest in (
        evidence["output_sha256"].items()
    ):

        assert sha256(SOURCE / name) == digest

    for name, digest in (
        evidence["input_sha256"].items()
    ):

        assert sha256(Path(name)) == digest

    split = read_json(
        Path("configs/primock57_split_v1.json")
    )

    cases = sorted(split["development"])

    assert len(cases) == 12

    assert not (
        set(cases)
        & set(split["evaluation_reserved"])
    )

    ids = {
        f"{case}_{speaker}"
        for case in cases
        for speaker in ["doctor", "patient"]
    }

    assert len(ids) == 24

    paths = [
        Path(name)
        for name in evidence["input_sha256"]
        if name.endswith(".jsonl")
    ]

    references_path = [
        p for p in paths
        if p.name == "refs.jsonl"
    ]

    assert len(references_path) == 1

    refs = read_jsonl(
        references_path[0],
        "reference"
    )

    assert set(refs) == ids

    predictions = {
        p.stem: read_jsonl(p, "prediction")
        for p in paths
        if p.name not in [
            "refs.jsonl",
            "reference_self_check.jsonl"
        ]
    }

    assert len(predictions) == 13

    historical_path = (
        ROOT
        / "asr_speechmatics_development_v1"
        / "asr_13_model_lexical_comparison_v1.csv"
    )

    with historical_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        historical = {
            r["model"]: r
            for r in csv.DictReader(file)
        }

    assert set(historical) == set(predictions)

    detailed = []
    summary = []

    for model, hypotheses in predictions.items():

        assert set(hypotheses) == ids

        model_rows = []

        for case in cases:

            for speaker in ["doctor", "patient"]:

                key = f"{case}_{speaker}"

                ref = refs[key]
                hyp = hypotheses[key]

                w = jiwer.process_words(ref, hyp)

                c = jiwer.process_characters(
                    ref.replace(" ", ""),
                    hyp.replace(" ", "")
                )

                row = {
                    "model": model,
                    "case_id": case,
                    "speaker_role": speaker,
                    "reference_words": (
                        w.hits
                        + w.substitutions
                        + w.deletions
                    ),
                    "word_substitutions": w.substitutions,
                    "word_deletions": w.deletions,
                    "word_insertions": w.insertions,
                    "word_errors": (
                        w.substitutions
                        + w.deletions
                        + w.insertions
                    ),
                    "reference_characters": (
                        c.hits
                        + c.substitutions
                        + c.deletions
                    ),
                    "character_errors": (
                        c.substitutions
                        + c.deletions
                        + c.insertions
                    )
                }

                assert row["reference_words"] > 0
                assert row["reference_characters"] > 0

                detailed.append(row)
                model_rows.append(row)

        total_words = sum(
            r["reference_words"]
            for r in model_rows
        )

        total_errors = sum(
            r["word_errors"]
            for r in model_rows
        )

        total_chars = sum(
            r["reference_characters"]
            for r in model_rows
        )

        total_char_errors = sum(
            r["character_errors"]
            for r in model_rows
        )

        assert total_words == 16446

        pooled_wer = 100 * total_errors / total_words
        pooled_cer = 100 * total_char_errors / total_chars

        assert math.isclose(
            pooled_wer,
            float(historical[model]["wer_pct"]),
            abs_tol=0.000001
        )

        assert math.isclose(
            pooled_cer,
            float(historical[model]["cer_pct"]),
            abs_tol=0.000001
        )

        for speaker in ["doctor", "patient"]:

            rows = [
                r for r in model_rows
                if r["speaker_role"] == speaker
            ]

            assert len(rows) == 12

            fields = [
                "reference_words",
                "word_substitutions",
                "word_deletions",
                "word_insertions",
                "word_errors",
                "reference_characters",
                "character_errors"
            ]

            totals = {
                field: sum(
                    r[field] for r in rows
                )
                for field in fields
            }

            wer = (
                100 * totals["word_errors"]
                / totals["reference_words"]
            )

            cer = (
                100 * totals["character_errors"]
                / totals["reference_characters"]
            )

            summary.append({
                "model": model,
                "speaker_role": speaker,
                "recordings": len(rows),
                **totals,
                "wer_pct": wer,
                "cer_pct": cer,
                "role_source": "known_recording_identity",
                "automatic_role_attribution_evaluated": False
            })

            print(
                model,
                "|", speaker,
                "| WER:", round(wer, 4),
                "| CER:", round(cer, 4)
            )

        print("Pooled lexical regression: PASS")

    assert len(detailed) == 312
    assert len(summary) == 26

    for role in ["doctor", "patient"]:

        assert len({
            r["reference_words"]
            for r in summary
            if r["speaker_role"] == role
        }) == 1

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    write_csv(
        OUTPUT / "speaker_role_per_recording_v1.csv",
        detailed
    )

    write_csv(
        OUTPUT / "speaker_role_summary_v1.csv",
        summary
    )

    report = {
        "status": "PASS",
        "models": 13,
        "consultations": 12,
        "recordings_per_model": 24,
        "per_recording_rows": 312,
        "summary_rows": 26,
        "reference_words_per_model": 16446,
        "role_source": "known_recording_identity",
        "automatic_role_attribution_evaluated": False,
        "diarization_evaluated": False,
        "reserved_evaluation_cases_used": False,
        "api_requests_submitted": 0,
        "new_inference": False,
        "source_verification_sha256": sha256(
            SOURCE / "verification_v1.json"
        ),
        "output_sha256": {
            p.name: sha256(p)
            for p in sorted(OUTPUT.glob("*.csv"))
        }
    }

    with (
        OUTPUT / "verification_v1.json"
    ).open("x", encoding="utf-8") as file:

        json.dump(report, file, indent=2)

    print("\nModels:", len(predictions))
    print("Per-recording evaluations:", len(detailed))
    print("Speaker-role summary rows:", len(summary))

    print("\nSPEAKER-ROLE LEXICAL EVALUATION: PASS")


if __name__ == "__main__":
    main()
