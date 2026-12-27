"""Extend the frozen Omi medical comparison to Speechmatics."""

import json
import subprocess

from pathlib import Path

import evaluate_asr_omi_medical_comparison_v1 as v1


ROOT = v1.ROOT

OLD = v1.OUTPUT

OUTPUT = (
    ROOT / "results/evaluation/"
    "asr_omi_medical_comparison_v4"
)

DETAILS = OUTPUT / "detailed_v4"

HISTORICAL = (
    ROOT / "results/evaluation/"
    "asr_omi_medical_comparison_v3"
)

HISTORICAL_DETAILS = HISTORICAL / "detailed_v3"

AZURE_ID = "Azure_MAI_Transcribe_2_5"

AZURE_LEXICAL = (
    ROOT / "results/evaluation/"
    "asr_azure_development_v1"
)

AZURE = (
    AZURE_LEXICAL / "omi_inputs"
    / f"{AZURE_ID}.jsonl"
)

DEEPGRAM_ID = "Deepgram_Nova3_Medical"

DEEPGRAM = (
    ROOT / "results/evaluation/"
    "asr_deepgram_development_v1/"
    "omi_inputs"
    / f"{DEEPGRAM_ID}.jsonl"
)

SPEECHMATICS_ID = "Speechmatics_Oak_1"
SPEECHMATICS_LEXICAL = ROOT / "results/evaluation/asr_speechmatics_development_v1"
SPEECHMATICS = SPEECHMATICS_LEXICAL / "omi_inputs" / f"{SPEECHMATICS_ID}.jsonl"
EXPECTED_SPEECHMATICS_HASH = "4888297736f0c69d147ce6353bff5816bb77541330f30ac7a3e79825bee2a7d2"

EXPECTED_BOARD_HASH = (
    "0485d5c9e3dc6c0a01362cf76f1cdc4a915bc07e65070bf78f557e9fd8e69af0"
)

EXPECTED_DEEPGRAM_HASH = (
    "f8438525269b8205980fb5ee975b24a528ab4d601d35c48ba7ae346123bfd094"
)


def normalize_terminal(text):

    return "\n".join(
        line.rstrip()
        for line in text.splitlines()
    ).strip()


def leaderboard_row(metrics):

    return {
        "word_edits": metrics["wer_errors"],
        "word_reference": metrics["wer_reference"],
        "medical_edits": metrics["mwer_errors"],
        "medical_reference": metrics["mwer_reference"],
        "drug_edits": metrics["drug_errors"],
        "drug_reference": metrics["drug_reference"],
        "ordered_wrong_missing": metrics["dose_errors"],
        "ordered_reference": metrics["dose_reference"]
    }


def main():

    assert not OUTPUT.exists(), (
        "V4 output already exists. Preserve it."
    )

    revision = subprocess.check_output(
        [
            "git", "-C", str(v1.OMI),
            "rev-parse", "HEAD"
        ],
        text=True
    ).strip()

    assert revision == v1.REVISION

    subprocess.run(
        [
            "git", "-C", str(v1.OMI),
            "diff", "--exit-code", "HEAD",
            "--", "medical_scorer"
        ],
        check=True
    )

    print("Official scorer revision: PASS")

    manifest_path = OLD / "omi_input_manifest_v1.json"

    manifest = v1.read_json(manifest_path)

    assert manifest["historical_regression_passes"] == 240
    assert manifest["prediction_rows"] == 240
    assert manifest["recordings"] == 24
    assert manifest["reserved_evaluation_cases_used"] is False

    original_models = manifest["models"]

    assert len(original_models) == 10

    for name, digest in manifest["export_sha256"].items():

        assert v1.sha256(v1.INPUTS / name) == digest, name

    assert v1.sha256(v1.BOARD) == EXPECTED_BOARD_HASH
    assert v1.sha256(DEEPGRAM) == EXPECTED_DEEPGRAM_HASH

    print("Frozen historical inputs: PASS")
    print("Frozen Deepgram predictions: PASS")
    print("Frozen reference board: PASS")

    old_verification = v1.read_json(
        HISTORICAL_DETAILS / "omi_detailed_verification_v3.json"
    )

    historical_reports = v1.read_json(
        HISTORICAL_DETAILS / "omi_official_detailed_reports.json"
    )

    historical_board_reports = v1.read_json(
        HISTORICAL_DETAILS / "omi_official_board_reports.json"
    )

    assert old_verification[
        "official_repository_revision"
    ] == revision

    assert old_verification[
        "reference_board_sha256"
    ] == EXPECTED_BOARD_HASH

    expected_profile = old_verification[
        "official_profile_sha256"
    ]

    refs = v1.INPUTS / "refs.jsonl"

    assert v1.sha256(refs) == old_verification[
        "reference_sha256"
    ]

    assert old_verification["models"] == 12
    assert old_verification["recording_evaluations"] == 288

    lexical = v1.read_json(
        AZURE_LEXICAL / "lexical_verification_v1.json"
    )

    assert lexical["models"] == 12
    assert lexical["recordings"] == 24
    assert lexical["historical_model_regressions"] == 11
    assert lexical["reserved_evaluation_cases_used"] is False
    assert lexical["api_requests_submitted"] == 0

    assert v1.sha256(refs) == lexical["reference_sha256"]

    assert v1.sha256(AZURE) == lexical[
        "azure_prediction_sha256"
    ]

    assert v1.sha256(
        ROOT / "results/asr/"
        "azure_mai_transcribe_2_5_eu_dev_v1/"
        "input_manifest_v1.json"
    ) == lexical["azure_input_manifest_sha256"]

    print("Frozen Azure predictions: PASS")

    speechmatics_lexical = v1.read_json(
        SPEECHMATICS_LEXICAL / "lexical_verification_v1.json"
    )
    assert speechmatics_lexical["models"] == 13
    assert speechmatics_lexical["historical_model_regressions"] == 12
    assert speechmatics_lexical["recordings"] == 24
    assert speechmatics_lexical["reserved_evaluation_cases_used"] is False
    assert speechmatics_lexical["api_requests_submitted"] == 0
    assert v1.sha256(refs) == speechmatics_lexical["reference_sha256"]
    assert v1.sha256(SPEECHMATICS) == EXPECTED_SPEECHMATICS_HASH
    assert v1.sha256(SPEECHMATICS) == speechmatics_lexical["speechmatics_prediction_sha256"]
    assert v1.sha256(ROOT / "results/asr/speechmatics_oak_1_eu_dev_v1/input_manifest_v1.json") == speechmatics_lexical["speechmatics_input_manifest_sha256"]
    print("Frozen Speechmatics predictions: PASS")

    board = v1.rb.load_board(v1.BOARD)

    identity = v1.rb.evaluate(
        board,
        v1.INPUTS / "reference_self_check.jsonl"
    )["pooled"]

    for key, value in v1.metric_fields(identity).items():

        if key.endswith("_errors"):
            assert value == 0

        if key.endswith("_reference"):
            assert value > 0

    print("Frozen-board self-check: PASS")

    historical_models = original_models + [DEEPGRAM_ID, AZURE_ID]

    models = historical_models + [SPEECHMATICS_ID]

    assert len(models) == 13

    summary = []
    per_record = []

    board_reports = {}
    direct_reports = {}

    official_leaderboard_input = {}

    old_regressions = 0

    expected_ids = {
        f"{case}_{speaker}"
        for case in manifest["development_cases"]
        for speaker in ["doctor", "patient"]
    }

    assert len(expected_ids) == 24

    for model in models:

        if model == DEEPGRAM_ID:

            prediction = DEEPGRAM

        elif model == AZURE_ID:

            prediction = AZURE
        elif model == SPEECHMATICS_ID:
            prediction = SPEECHMATICS
        else:

            prediction = v1.INPUTS / f"{model}.jsonl"

        board_report = v1.rb.evaluate(
            board,
            prediction
        )

        direct_report = v1.official_score.score_manifest(
            refs,
            prediction,
            per_record=True
        )

        pooled = board_report["pooled"]
        direct = direct_report["pooled"]

        v1.compare_official_counts(pooled, direct)

        assert direct["recordings"] == 24

        assert set(direct_report["by_id"]) == expected_ids

        assert direct_report[
            "reference_sha256"
        ] == v1.sha256(refs)

        assert direct_report[
            "predictions_sha256"
        ] == v1.sha256(prediction)

        assert direct_report[
            "profile_sha256"
        ] == expected_profile

        metrics = v1.metric_fields(pooled)

        for name in v1.METRICS:

            assert metrics[
                f"{name}_reference"
            ] == old_verification[
                "reference_denominators"
            ][name]

        if model != SPEECHMATICS_ID:

            old_report = historical_reports[model]

            assert direct == old_report["pooled"]

            assert direct_report["by_id"] == (
                old_report["by_id"]
            )

            assert pooled == (
                historical_board_reports[model]["pooled"]
            )

            assert direct_report["profile_sha256"] == (
                old_report["profile_sha256"]
            )

            old_regressions += 1

        summary.append({
            "model": model,
            "recordings": 24,
            **direct,
            **metrics
        })

        for record_id, counts in (
            direct_report["by_id"].items()
        ):

            case, role = record_id.rsplit("_", 1)

            per_record.append({
                "model": model,
                "recording_id": record_id,
                "case_id": case,
                "speaker": role,
                **counts
            })

        board_reports[model] = board_report
        direct_reports[model] = direct_report

        official_leaderboard_input[model] = (
            leaderboard_row(metrics)
        )

        print(
            model,
            "| WER:", round(metrics["wer_pct"], 4),
            "| M-WER:", round(metrics["mwer_pct"], 4),
            "| Drug:", round(metrics["drug_pct"], 4),
            "| Dose:", round(metrics["dose_pct"], 4)
        )

    assert old_regressions == 12
    assert len(summary) == 13
    assert len(per_record) == 312

    original_leaderboard = v1.lb.leaderboard({
        model: official_leaderboard_input[model]
        for model in historical_models
    })

    saved_leaderboard = v1.read_terminal_text(
        HISTORICAL / "omi_development_leaderboard_v3.txt"
    )

    assert normalize_terminal(
        original_leaderboard
    ) == normalize_terminal(
        saved_leaderboard
    )

    print("\nHistorical model regressions: 12/12 PASS")
    print("Historical recording regressions: 288/288 PASS")
    print("Original official leaderboard: PASS")

    combined_leaderboard = v1.lb.leaderboard(
        official_leaderboard_input
    )

    summary.sort(
        key=lambda row: row["wer_pct"]
    )

    DETAILS.mkdir(
        parents=True,
        exist_ok=False
    )

    v1.save_csv(
        DETAILS / "omi_medical_model_summary.csv",
        summary
    )

    v1.save_csv(
        DETAILS / "omi_medical_per_recording.csv",
        per_record
    )

    v1.save_json(
        DETAILS / "omi_official_board_reports.json",
        board_reports
    )

    v1.save_json(
        DETAILS / "omi_official_detailed_reports.json",
        direct_reports
    )

    with (
        OUTPUT / "omi_development_leaderboard_v4.txt"
    ).open("x", encoding="utf-8") as file:

        file.write(combined_leaderboard)

    report = {
        "experiment_id": (
            "asr_omi_medical_comparison_v4"
        ),
        "parent_experiment": (
            "asr_omi_medical_comparison_v3"
        ),
        "official_repository_revision": revision,
        "official_profile_sha256": expected_profile,
        "reference_board_sha256": v1.sha256(v1.BOARD),
        "reference_sha256": v1.sha256(refs),
        "original_input_manifest_sha256": (
            v1.sha256(manifest_path)
        ),
        "deepgram_prediction_sha256": (
            v1.sha256(DEEPGRAM)
        ),
        "deepgram_model": DEEPGRAM_ID,
        "azure_model": AZURE_ID,
        "azure_prediction_sha256": v1.sha256(AZURE),
        "speechmatics_model": SPEECHMATICS_ID,
        "speechmatics_prediction_sha256": v1.sha256(SPEECHMATICS),
        "models": 13,
        "recordings": 24,
        "recording_evaluations": 312,
        "historical_model_regressions": 12,
        "historical_recording_regressions": 288,
        "reference_denominators": (
            old_verification["reference_denominators"]
        ),
        "official_interfaces_agree": True,
        "official_leaderboard_regression": "PASS",
        "reserved_evaluation_cases_used": False,
        "asr_inference_repeated": False,
        "evaluator_sha256": v1.sha256(
            Path(__file__)
        )
    }

    v1.save_json(
        DETAILS / "omi_detailed_verification_v4.json",
        report
    )

    print("\nCOMBINED OFFICIAL LEADERBOARD")
    print(combined_leaderboard)

    print("\nModels evaluated: 13")
    print("Recording evaluations: 312")
    print("Shared scoring profile: PASS")
    print("Shared reference denominators: PASS")
    print("Reserved evaluation cases used: False")
    print("ASR inference repeated: False")

    print("\nTHIRTEEN-MODEL OMI MEDICAL EVALUATION: PASS")


if __name__ == "__main__":

    main()
