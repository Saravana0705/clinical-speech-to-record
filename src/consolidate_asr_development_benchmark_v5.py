"""Consolidate validated ASR development evidence into V5."""

import csv
import json
import math
import re
from itertools import product
from pathlib import Path
from zipfile import ZipFile
from importlib.metadata import version

import jiwer

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path,
    asr_path,
    score_speaker,
    normalize,
    canonicalize,
    read,
    sha
)

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/evaluation"
OLD = EVAL / "asr_open_model_comparison_v4"
OUT = EVAL / "asr_open_model_comparison_v5"

ASR = ROOT / "results/asr"

GRANITE = ASR / "granite_turboctc_development_execution_v1"
CANARY = ASR / "canary_qwen_development_execution_v1"

GRANITE_MODEL = "Granite_TurboCTC_470M"
CANARY_MODEL = "Canary_Qwen_2_5B"

MODELS_V4 = [
    "B0_Whisper_small_en",
    "O1_Whisper_large_v3",
    "O2_Parakeet",
    "O3_Qwen3_ASR_1_7B",
    "O18_Cohere_Transcribe_2",
    "O19_Cohere_Nano",
    "MedASR",
    "TranscribePsy2_0_6B"
]

PRIMARY_MODELS = MODELS_V4 + [GRANITE_MODEL]
FULL_MODELS = PRIMARY_MODELS + [CANARY_MODEL]

CASES = list(DEVELOPMENT)
ROLES = ["doctor", "patient"]

FIELDS = [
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

PRIMARY_EXTRA = [
    "reference_annotated_seconds",
    "excluded_seconds",
    "hypothesis_word_entries_excluded",
    "zero_duration_word_entries"
]

PRIMARY_EXPECTED = [
    (1297, 3421),
    (1253, 3437),
    (1282, 3419),
    (1106, 2846),
    (492, 1299),
    (662, 1878),
    (4687, 13588),
    (637, 1705),
    (1335, 3430)
]

FULL_EXPECTED = [
    (2668, 7287),
    (2355, 6585),
    (2499, 6788),
    (1938, 5027),
    (1375, 3872),
    (1731, 5080),
    (8528, 25092),
    (1533, 4331),
    (2810, 7672),
    (2306, 6328)
]

INPUT_HASHES = {}


def track(path):

    INPUT_HASHES[
        path.relative_to(ROOT).as_posix()
    ] = sha(path)


def load_json(path):

    track(path)

    return read(path)


def load_csv(path):

    track(path)

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_csv(name, rows):

    assert rows

    with (OUT / name).open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print(name, len(rows), "rows")


def numeric_row(row, policy):

    result = {
        k: row[k]
        for k in ("model", "case_id", "speaker")
    }

    for field in FIELDS:

        result[field] = int(row[field])

    if policy == "primary":

        for field in PRIMARY_EXTRA:

            if field.endswith("_seconds"):

                result[field] = float(row[field])

            else:

                result[field] = int(row[field])

    result["wer_pct"] = (
        100 * result["word_errors"]
        / result["reference_words"]
    )

    result["cer_pct"] = (
        100 * result["character_errors"]
        / result["reference_characters"]
    )

    for field in ("wer_pct", "cer_pct"):

        assert math.isclose(
            result[field],
            float(row[field]),
            abs_tol=1e-8
        )

    return result


def normalized(text):

    return canonicalize(normalize(text))


def clean_reference(text):

    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:

        text = text.replace(marker, " ")

    assert not re.findall(r"<[^>]+>", text)

    return text


def score_text(ref, hyp):

    assert ref.strip()

    w = jiwer.process_words(ref, hyp)

    c = jiwer.process_characters(
        "".join(ref.split()),
        "".join(hyp.split())
    )

    nw = w.hits + w.substitutions + w.deletions
    nc = c.hits + c.substitutions + c.deletions

    ew = w.substitutions + w.deletions + w.insertions
    ec = c.substitutions + c.deletions + c.insertions

    return {
        "reference_words": nw,
        "substitutions": w.substitutions,
        "deletions": w.deletions,
        "insertions": w.insertions,
        "word_errors": ew,
        "reference_characters": nc,
        "character_substitutions": c.substitutions,
        "character_deletions": c.deletions,
        "character_insertions": c.insertions,
        "character_errors": ec,
        "wer_pct": 100 * ew / nw,
        "cer_pct": 100 * ec / nc
    }


def aggregate(rows, policy, **labels):

    assert rows

    fields = FIELDS + (
        PRIMARY_EXTRA if policy == "primary" else []
    )

    result = {
        **labels,
        **{
            k: sum(r[k] for r in rows)
            for k in fields
        }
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


def verify_archive(folder, archive, manifest_name, digest, count):

    assert sha(archive) == digest

    track(archive)

    path = folder / manifest_name

    manifest = load_json(path)

    assert len(manifest["files"]) == count

    assert manifest["development_cases"] == 12

    assert manifest["recordings"] == 24

    assert manifest[
        "reserved_evaluation_cases_used"
    ] is False

    with ZipFile(archive) as z:

        assert z.testzip() is None

        assert z.read(manifest_name) == path.read_bytes()

        assert len(z.namelist()) == count + 1

    for name, metadata in manifest["files"].items():

        file = folder / name

        assert file.stat().st_size == metadata["bytes"]

        assert sha(file) == metadata["sha256"]

    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p != path
    }

    assert actual == set(manifest["files"])

    print(folder.name, "archive and evidence: PASS")

    return manifest


def validate_rows(rows, models, policy, expected):

    index = {
        (r["model"], r["case_id"], r["speaker"]): r
        for r in rows
    }

    assert len(rows) == len(index)

    assert set(index) == set(product(
        models, CASES, ROLES
    ))

    base = models[0]

    for model, target in zip(models, expected):

        group = [
            r for r in rows
            if r["model"] == model
        ]

        for r in group:

            baseline = index[
                base, r["case_id"], r["speaker"]
            ]

            for key in [
                "reference_words",
                "reference_characters"
            ]:

                assert r[key] == baseline[key]

            if policy == "primary":

                for key in [
                    "reference_annotated_seconds",
                    "excluded_seconds"
                ]:

                    assert math.isclose(
                        r[key],
                        baseline[key],
                        abs_tol=1e-6
                    )

            assert r["word_errors"] == sum(
                r[k]
                for k in [
                    "substitutions",
                    "deletions",
                    "insertions"
                ]
            )

            assert r["character_errors"] == sum(
                r[k]
                for k in [
                    "character_substitutions",
                    "character_deletions",
                    "character_insertions"
                ]
            )

        summary = aggregate(group, policy)

        assert (
            summary["word_errors"],
            summary["character_errors"]
        ) == target, (model, summary)

        denominator = (
            (9893, 38874)
            if policy == "primary"
            else (16446, 64522)
        )

        assert (
            summary["reference_words"],
            summary["reference_characters"]
        ) == denominator

        print(
            policy, model,
            f'WER: {summary["wer_pct"]:.4f}%',
            f'CER: {summary["cer_pct"]:.4f}%',
            "Regression: PASS"
        )


def output_groups(rows, models, policy):

    summary = []
    consultations = []
    speakers = []

    for model in models:

        group = [
            r for r in rows
            if r["model"] == model
        ]

        summary.append(
            aggregate(group, policy, model=model)
        )

        for case in CASES:

            subset = [
                r for r in group
                if r["case_id"] == case
            ]

            assert len(subset) == 2

            consultations.append(
                aggregate(
                    subset,
                    policy,
                    model=model,
                    case_id=case
                )
            )

        for role in ROLES:

            subset = [
                r for r in group
                if r["speaker"] == role
            ]

            assert len(subset) == 12

            speakers.append(
                aggregate(
                    subset,
                    policy,
                    model=model,
                    speaker=role
                )
            )

    return summary, consultations, speakers


def main():

    assert not OUT.exists(), (
        "Preserve existing V5 output directory"
    )

    assert version("jiwer") == "4.0.0"

    scorer = ROOT / "src/evaluate_asr_development.py"

    assert sha(scorer) == (
        "ee7a0dab90a097b6889defd74baea49a9b"
        "4c07d819d642e65151b78d361c4b22"
    )

    track(scorer)

    split = load_json(
        ROOT / "configs/primock57_split_v1.json"
    )

    assert len(CASES) == 12

    assert set(CASES) == set(split["development"])

    assert len(split["evaluation_reserved"]) == 45

    assert not (
        set(CASES) & set(split["evaluation_reserved"])
    )

    assert split["dataset_commit"] == DATASET_COMMIT

    # Verify original V4 source identities.

    verification = load_json(
        OLD / "benchmark_verification.json"
    )

    assert verification["status"] == "PASS"

    assert verification["speaker_evaluations"] == 192

    for name, digest in verification[
        "transcript_sha256"
    ].items():

        path = ROOT / name

        assert sha(path) == digest

        track(path)

    for case in CASES:

        assert sha(
            reference_path(ROOT, case)
        ) == verification["reference_sha256"][case]

        track(reference_path(ROOT, case))

    print("V4 reference and transcript identity: PASS")

    # Read historical V4 numeric exports.

    primary = [
        numeric_row(r, "primary")
        for r in load_csv(
            OLD / "per_speaker_comparison.csv"
        )
    ]

    full = [
        numeric_row(r, "full")
        for r in load_csv(
            OLD / "full_transcript_per_recording.csv"
        )
    ]

    validate_rows(
        primary, MODELS_V4,
        "primary", PRIMARY_EXPECTED[:8]
    )

    validate_rows(
        full, MODELS_V4,
        "full", FULL_EXPECTED[:8]
    )

    # Verify new evidence archives and extracted files.

    gm = verify_archive(
        GRANITE,
        ASR / "archives/"
        "granite_turboctc_development_execution_v1_COMPLETE.zip",
        "granite_execution_manifest_v1.json",
        "f8cd9bbf2810b008b6e587420dd8b01dc"
        "155c79dd2e15416def0a3c0743694fa",
        533
    )

    cm = verify_archive(
        CANARY,
        ASR / "archives/"
        "canary_qwen_development_execution_v1_COMPLETE.zip",
        "canary_qwen_development_execution_manifest_v1.json",
        "d92abb14263d0309b8c2916cd944795bb"
        "d76630de63b7a77635c3b6954108cf0",
        471
    )

    assert gm["common_transcripts"] == 12

    assert cm["completed_chunks"] == 420

    assert cm["excluded_recordings"] == 0

    assert cm["manual_transcript_corrections"] == 0

    assert cm["word_timestamps_available"] is False

    granite_report = load_json(
        EVAL / "granite_turboctc_development_v1/"
        "granite_development_scores_v1.json"
    )

    canary_report = load_json(
        EVAL / "asr_canary_qwen_development_v1/"
        "full_transcript_evaluation.json"
    )

    canary_saved = {
        (r["case_id"], r["speaker"]): r
        for r in load_csv(
            EVAL / "asr_canary_qwen_development_v1/"
            "full_transcript_per_recording.csv"
        )
    }

    assert len(canary_saved) == 24

    anomalies = []

    for case in CASES:

        reference = load_json(
            reference_path(ROOT, case)
        )

        baseline = load_json(
            asr_path(ROOT, case)
        )

        granite_path = (
            GRANITE / "development/common/"
            / case / "asr_transcript.json"
        )

        granite = load_json(granite_path)

        assert granite["case_id"] == case

        assert reference["case_id"] == case

        assert granite["dataset_commit"] == DATASET_COMMIT

        assert reference["dataset_commit"] == DATASET_COMMIT

        assert granite["experiment_id"] == gm[
            "experiment_id"
        ]

        for role in ROLES:

            g = granite["roles"][role]
            b = baseline["roles"][role]

            cp = (
                CANARY / "recordings" /
                case / f"{role}.json"
            )

            canary = load_json(cp)

            assert canary["case_id"] == case
            assert canary["role"] == role

            assert canary["experiment_id"] == cm[
                "experiment_id"
            ]

            assert (
                g["audio_sha256"]
                == b["audio_sha256"]
                == canary["audio_sha256"]
            )

            assert math.isclose(
                g["audio_duration_seconds"],
                b["audio_duration_seconds"],
                abs_tol=0.001
            )

            assert math.isclose(
                canary["audio_duration_seconds"],
                b["audio_duration_seconds"],
                abs_tol=0.001
            )

            # Granite: primary clear-interval policy.

            p = score_speaker(
                case, role, reference, granite
            )

            base_p = score_speaker(
                case, role, reference, baseline
            )

            assert p["normalized_reference"] == (
                base_p["normalized_reference"]
            )

            p_scores = score_text(
                p["normalized_reference"],
                p["normalized_hypothesis"]
            )

            for field in [
                "reference_words",
                "substitutions",
                "deletions",
                "insertions"
            ]:

                assert p_scores[field] == p[field]

            primary.append({
                "model": GRANITE_MODEL,
                "case_id": case,
                "speaker": role,
                **p_scores,
                **{
                    field: p[field]
                    for field in PRIMARY_EXTRA
                }
            })

            # Shared full-transcript reference.

            ref = normalized(
                " ".join(
                    clean_reference(u["text"])
                    for u in reference["utterances"]
                    if u["speaker"] == role
                )
            )

            granite_words = [
                word["text"]
                for segment in g["segments"]
                for word in segment.get("words", [])
            ]

            full.append({
                "model": GRANITE_MODEL,
                "case_id": case,
                "speaker": role,
                **score_text(
                    ref,
                    normalized(" ".join(granite_words))
                )
            })

            # Canary-Qwen: full transcript only.

            assert canary["full_audio_coverage"] is True

            raw = " ".join(
                c["transcription"].strip()
                for c in canary["chunks"]
                if c["transcription"].strip()
            )

            assert raw == canary["transcription"]

            for chunk in canary["chunks"]:

                if chunk["generation_limit_possible"]:

                    anomalies.append((
                        case,
                        role,
                        chunk["chunk_index"]
                    ))

            c_scores = score_text(
                ref, normalized(raw)
            )

            for field in FIELDS:

                assert c_scores[field] == int(
                    canary_saved[case, role][field]
                )

            full.append({
                "model": CANARY_MODEL,
                "case_id": case,
                "speaker": role,
                **c_scores
            })

        print("New model scoring:", case, "PASS")

    assert anomalies == [
        ("day5_consultation06", "patient", 19)
    ]

    validate_rows(
        primary,
        PRIMARY_MODELS,
        "primary",
        PRIMARY_EXPECTED
    )

    validate_rows(
        full,
        FULL_MODELS,
        "full",
        FULL_EXPECTED
    )

    ps, pc, pr = output_groups(
        primary, PRIMARY_MODELS, "primary"
    )

    fs, fc, fr = output_groups(
        full, FULL_MODELS, "full"
    )

    # Reproduce saved Granite and Canary-Qwen counts.

    for model, summary, key in [
        (GRANITE_MODEL, ps, "primary_granite"),
        (GRANITE_MODEL, fs, "full_granite")
    ]:

        row = next(
            r for r in summary if r["model"] == model
        )

        for field in FIELDS:

            assert row[field] == (
                granite_report["summary"][key][field]
            )

    for field in FIELDS:

        assert fs[-1][field] == (
            canary_report["summary"][0][field]
        )

    print("Granite historical report regression: PASS")
    print("Canary-Qwen historical report regression: PASS")

    # Calculate baseline improvements and policy sensitivity.

    primary_index = {r["model"]: r for r in ps}

    for r in ps:

        r["wer_reduction_pp"] = (
            ps[0]["wer_pct"] - r["wer_pct"]
        )

        r["relative_wer_reduction_pct"] = (
            100 * r["wer_reduction_pp"]
            / ps[0]["wer_pct"]
        )

        r["cer_reduction_pp"] = (
            ps[0]["cer_pct"] - r["cer_pct"]
        )

    for r in fs:

        p = primary_index.get(r["model"])

        r["primary_wer_pct"] = (
            p["wer_pct"] if p else None
        )

        r["primary_cer_pct"] = (
            p["cer_pct"] if p else None
        )

        r["wer_change_pp"] = (
            r["wer_pct"] - p["wer_pct"] if p else None
        )

        r["cer_change_pp"] = (
            r["cer_pct"] - p["cer_pct"] if p else None
        )

        r["full_wer_improvement_vs_baseline_pp"] = (
            fs[0]["wer_pct"] - r["wer_pct"]
        )

        r["full_relative_wer_reduction_pct"] = (
            100 * r["full_wer_improvement_vs_baseline_pp"]
            / fs[0]["wer_pct"]
        )

    for metric in ("wer", "cer"):

        for rank, row in enumerate(
            sorted(fs, key=lambda r: r[metric + "_pct"]),
            start=1
        ):

            row["full_" + metric + "_rank"] = rank

    assert len(primary) == 216
    assert len(full) == 240
    assert len(ps) == 9
    assert len(fs) == 10
    assert len(pc) == 108
    assert len(fc) == 120
    assert len(pr) == 18
    assert len(fr) == 20

    OUT.mkdir(parents=True, exist_ok=False)

    exports = {
        "model_summary.csv": ps,
        "per_consultation_comparison.csv": pc,
        "per_speaker_comparison.csv": primary,
        "speaker_role_summary.csv": pr,
        "full_transcript_model_summary.csv": fs,
        "full_transcript_per_consultation.csv": fc,
        "full_transcript_per_recording.csv": full,
        "full_transcript_speaker_summary.csv": fr
    }

    for name, rows in exports.items():

        # Use a consistent column order for all rows.

        write_csv(name, rows)

    report = {
        "version": 5,
        "status": "PASS",
        "primary_policy": "clear_intervals_spelling_v2",
        "full_policy": "full_transcript_sensitivity_v1",
        "development_cases": CASES,
        "primary_models": PRIMARY_MODELS,
        "full_models": FULL_MODELS,
        "primary_recording_evaluations": 216,
        "full_recording_evaluations": 240,
        "primary_reference_words": 9893,
        "primary_reference_characters": 38874,
        "full_reference_words": 16446,
        "full_reference_characters": 64522,
        "reserved_cases_scored": False,
        "historical_v4_preserved": True,
        "historical_edit_count_regression": "PASS",
        "canary_primary_eligible": False,
        "canary_generation_anomalies_retained": len(
            anomalies
        ),
        "vibevoice_quantitative_benchmark": False,
        "jiwer_version": version("jiwer"),
        "script_sha256": sha(Path(__file__)),
        "input_sha256": INPUT_HASHES,
        "primary_summary": ps,
        "full_summary": fs
    }

    (OUT / "benchmark_verification.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nV5 PRIMARY RESULTS")

    for r in sorted(ps, key=lambda r: r["wer_pct"]):

        print(
            r["model"],
            f'WER: {r["wer_pct"]:.4f}%',
            f'CER: {r["cer_pct"]:.4f}%'
        )

    print("\nV5 FULL TRANSCRIPT RESULTS")

    for r in sorted(fs, key=lambda r: r["wer_pct"]):

        print(
            r["model"],
            f'WER: {r["wer_pct"]:.4f}%',
            f'CER: {r["cer_pct"]:.4f}%'
        )

    print("\nPrimary evaluations: 216")
    print("Full transcript evaluations: 240")
    print("Reserved cases scored: False")
    print("Historical V4 preserved: True")
    print("\nV5 CONSOLIDATED ACCURACY EXPORT: PASS")


if __name__ == "__main__":

    main()