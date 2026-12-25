
"""Export detailed counts from the unchanged official Omi scorer."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OMI = ROOT.parent / "medical-STT-eval"

OUTPUT = (
    ROOT / "results/evaluation/"
    "asr_omi_medical_comparison_v1"
)

INPUTS = OUTPUT / "inputs"
DETAILS = OUTPUT / "detailed_v1"

BOARD = OUTPUT / "omi_reference_board_v1.json"

REVISION = "00cf1f0530bb5f917c69b9edcc371a08aa433dc3"

sys.path.insert(0, str(OMI / "medical_scorer"))

import leaderboard as lb
import reference_board as rb
import score as official_score


METRICS = {
    "wer": (
        "word_errors",
        "reference_words"
    ),
    "mwer": (
        "medical_errors",
        "medical_reference"
    ),
    "drug": (
        "drug_errors",
        "drug_reference"
    ),
    "dose": (
        "medication_quantity_wrong_or_missing",
        "medication_quantity_reference"
    )
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_terminal_text(path):

    raw = path.read_bytes()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16").strip()

    return raw.decode("utf-8-sig").strip()


def save_json(path, data):

    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def save_csv(path, rows):

    assert rows

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(rows)


def metric_fields(pooled):

    result = {}

    for name, (error_key, denominator_key) in METRICS.items():

        errors = pooled.get(error_key, 0)
        denominator = pooled.get(denominator_key, 0)

        result[f"{name}_errors"] = errors
        result[f"{name}_reference"] = denominator

        result[f"{name}_pct"] = (
            100 * errors / denominator
            if denominator else None
        )

    return result


def compare_official_counts(board_result, direct_result):

    for errors, denominator in METRICS.values():

        for key in (errors, denominator):

            assert board_result.get(key, 0) == (
                direct_result.get(key, 0)
            ), (
                "Official scoring interfaces disagree",
                key,
                board_result.get(key, 0),
                direct_result.get(key, 0)
            )


def main():

    assert not DETAILS.exists(), (
        "Detailed output already exists. Preserve it."
    )

    revision = subprocess.check_output(
        ["git", "-C", str(OMI), "rev-parse", "HEAD"],
        text=True
    ).strip()

    assert revision == REVISION

    subprocess.run(
        [
            "git", "-C", str(OMI),
            "diff", "--exit-code", "HEAD",
            "--", "medical_scorer"
        ],
        check=True
    )

    manifest_path = OUTPUT / "omi_input_manifest_v1.json"

    manifest = read_json(manifest_path)

    assert manifest["prediction_rows"] == 240
    assert manifest["historical_regression_passes"] == 240
    assert manifest["reserved_evaluation_cases_used"] is False

    models = manifest["models"]

    assert len(models) == 10

    for name, digest in manifest["export_sha256"].items():

        assert sha256(INPUTS / name) == digest, name

    refs = INPUTS / "refs.jsonl"

    board = rb.load_board(BOARD)

    # Revalidate reference self-check using frozen board.

    identity = rb.evaluate(
        board,
        INPUTS / "reference_self_check.jsonl"
    )["pooled"]

    for key, value in metric_fields(identity).items():

        if key.endswith("_errors"):
            assert value == 0, (key, value)

        if key.endswith("_reference"):
            assert value > 0, (key, value)

    print("Frozen-board reference self-check: PASS")

    summary = []
    per_record = []

    board_reports = {}
    direct_reports = {}

    profile_hashes = set()
    denominators = set()

    official_leaderboard_input = {}

    for model in models:

        prediction = INPUTS / f"{model}.jsonl"

        board_report = rb.evaluate(board, prediction)

        direct_report = official_score.score_manifest(
            refs,
            prediction,
            per_record=True
        )

        pooled = board_report["pooled"]
        direct = direct_report["pooled"]

        compare_official_counts(pooled, direct)

        assert direct["recordings"] == 24

        assert len(direct_report["by_id"]) == 24

        assert direct_report["reference_sha256"] == sha256(refs)

        assert direct_report["predictions_sha256"] == sha256(
            prediction
        )

        profile_hashes.add(
            direct_report["profile_sha256"]
        )

        metrics = metric_fields(pooled)

        denominators.add(tuple(
            metrics[f"{name}_reference"]
            for name in METRICS
        ))

        summary.append({
            "model": model,
            "recordings": 24,
            **direct,
            **metrics
        })

        for record_id, counts in direct_report["by_id"].items():

            case, role = record_id.rsplit("_", 1)

            assert case in manifest["development_cases"]
            assert role in ("doctor", "patient")

            per_record.append({
                "model": model,
                "recording_id": record_id,
                "case_id": case,
                "speaker": role,
                **counts
            })

        board_reports[model] = board_report
        direct_reports[model] = direct_report

        # Exact field mapping from official leaderboard.py.

        official_leaderboard_input[model] = {
            "word_edits": metrics["wer_errors"],
            "word_reference": metrics["wer_reference"],

            "medical_edits": metrics["mwer_errors"],
            "medical_reference": metrics["mwer_reference"],

            "drug_edits": metrics["drug_errors"],
            "drug_reference": metrics["drug_reference"],

            "ordered_wrong_missing": metrics["dose_errors"],
            "ordered_reference": metrics["dose_reference"]
        }

        print(
            model,
            "| WER:", round(metrics["wer_pct"], 4),
            "| M-WER:", round(metrics["mwer_pct"], 4),
            "| Official interface regression: PASS"
        )

    assert len(profile_hashes) == 1
    assert len(denominators) == 1

    assert len(summary) == 10
    assert len(per_record) == 240

    # Reproduce original official leaderboard using exact counts.

    reconstructed = lb.leaderboard(
        official_leaderboard_input
    ).strip()

    previous = read_terminal_text(
        OUTPUT / "omi_development_leaderboard_v1.txt"
    )

    # Normalize line endings for platform-independent comparison.
    # Preserve every leaderboard value and row.

    reconstructed_normalized = "\n".join(
        line.rstrip()
        for line in reconstructed.splitlines()
    ).strip()

    previous_normalized = "\n".join(
        line.rstrip()
        for line in previous.splitlines()
    ).strip()

    if reconstructed_normalized != previous_normalized:

        import difflib

        differences = "\n".join(
            difflib.unified_diff(
                previous_normalized.splitlines(),
                reconstructed_normalized.splitlines(),
                fromfile="saved_official_leaderboard",
                tofile="reconstructed_leaderboard",
                lineterm=""
            )
        )

        print("\nLEADERBOARD DIFFERENCES:")
        print(differences)

        raise AssertionError(
            "Detailed counts do not reproduce "
            "the saved leaderboard after line-ending normalization"
        )

    print("Leaderboard text normalization: PASS")

    print("Original official leaderboard regression: PASS")

    summary.sort(key=lambda row: row["wer_pct"])

    DETAILS.mkdir(parents=True, exist_ok=False)

    save_csv(
        DETAILS / "omi_medical_model_summary.csv",
        summary
    )

    save_csv(
        DETAILS / "omi_medical_per_recording.csv",
        per_record
    )

    save_json(
        DETAILS / "omi_official_board_reports.json",
        board_reports
    )

    save_json(
        DETAILS / "omi_official_detailed_reports.json",
        direct_reports
    )

    counts = dict(zip(
        METRICS,
        next(iter(denominators))
    ))

    report = {
        "experiment_id": "asr_omi_medical_comparison_v1",

        "official_repository_revision": revision,
        "official_profile_sha256": next(iter(profile_hashes)),

        "reference_board_sha256": sha256(BOARD),
        "reference_sha256": sha256(refs),
        "input_manifest_sha256": sha256(manifest_path),

        "models": 10,
        "recordings": 24,
        "recording_evaluations": 240,

        "reference_denominators": counts,

        "official_interfaces_agree": True,
        "official_leaderboard_regression": "PASS",

        "reserved_evaluation_cases_used": False,
        "asr_inference_repeated": False
    }

    save_json(
        DETAILS / "omi_detailed_verification_v1.json",
        report
    )

    print("\nREFERENCE DENOMINATORS")
    print(json.dumps(counts, indent=2))

    print("\nEXACT POOLED RESULTS")

    for row in summary:

        print(
            row["model"],
            "| WER:",
            f'{row["wer_errors"]}/{row["wer_reference"]}',
            "| Medical:",
            f'{row["mwer_errors"]}/{row["mwer_reference"]}',
            "| Drugs:",
            f'{row["drug_errors"]}/{row["drug_reference"]}',
            "| Dose:",
            f'{row["dose_errors"]}/{row["dose_reference"]}'
        )

    print("\nDetailed recording evaluations: 240")
    print("Shared scoring profile: PASS")
    print("Shared reference denominators: PASS")
    print("Original leaderboard regression: PASS")
    print("Reserved evaluation cases used: False")

    print("\nOMI DETAILED MEDICAL EVALUATION: PASS")


if __name__ == "__main__":
    main()
