"""Plot combined lexical and medical development results."""

import csv
import json

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]

EVALUATION = ROOT / "results/evaluation"

LEXICAL = (
    EVALUATION /
    "asr_speechmatics_development_v1/"
    "asr_13_model_lexical_comparison_v1.csv"
)

MEDICAL = (
    EVALUATION /
    "asr_omi_medical_comparison_v4/detailed_v4/"
    "omi_medical_model_summary.csv"
)

VERIFICATION = (
    MEDICAL.parent /
    "omi_detailed_verification_v4.json"
)

OUTPUT = (
    EVALUATION /
    "asr_omi_medical_comparison_v4/combined_v4"
)

NAMES = {
    "B0_Whisper_small_en": "Whisper small.en",
    "O1_Whisper_large_v3": "Whisper large-v3",
    "O2_Parakeet": "Parakeet TDT 0.6B v2",
    "O3_Qwen3_ASR_1_7B": "Qwen3-ASR 1.7B",
    "O18_Cohere_Transcribe_2": "Cohere Transcribe 2.0",
    "O19_Cohere_Nano": "Cohere Nano",
    "MedASR": "MedASR",
    "TranscribePsy2_0_6B": "TranscribePsy2 0.6B",
    "Granite_TurboCTC_470M": "Granite TurboCTC 470M",
    "Canary_Qwen_2_5B": "Canary-Qwen 2.5B",
    "Deepgram_Nova3_Medical": "Deepgram Nova-3 Medical",
    "Azure_MAI_Transcribe_2_5": "Azure MAI-Transcribe-2.5",
    "Speechmatics_Oak_1": "Speechmatics Oak 1"
}


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return {
            row["model"]: row
            for row in csv.DictReader(file)
        }


def plot(rows, metric, title, filename, denominator=None):

    ordered = sorted(
        rows,
        key=lambda row: row[metric]
    )

    names = [row["display_name"] for row in ordered]
    values = [row[metric] for row in ordered]

    colors = []

    for row in ordered:

        if row["model"] in {
            "Deepgram_Nova3_Medical",
            "Azure_MAI_Transcribe_2_5",
            "Speechmatics_Oak_1"
        }:

            colors.append("#D39A38")

        elif row["model"] == "B0_Whisper_small_en":

            colors.append("#758197")

        else:

            colors.append("#447FA4")

    fig, ax = plt.subplots(figsize=(12, 9.2))

    bars = ax.barh(
        names,
        values,
        color=colors,
        height=0.65
    )

    ax.invert_yaxis()

    ax.set_title(title, fontsize=16, pad=15)
    ax.set_xlabel("Error rate (%) - lower is better")

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    maximum = max(values)

    ax.set_xlim(0, maximum * 1.35)

    for bar, row in zip(bars, ordered):

        value = row[metric]

        label = f"{value:.2f}%"

        if denominator is not None:

            label += (
                f" ({row[metric + '_errors']}/"
                f"{denominator})"
            )

        ax.text(
            value + maximum * 0.012,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=10
        )

    fig.legend(
        handles=[
            Patch(color="#447FA4", label="Open-model configuration"),
            Patch(color="#D39A38", label="Commercial API"),
            Patch(color="#758197", label="Original baseline")
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        frameon=False
    )

    fig.text(
        0.5,
        0.02,
        "PriMock57: 12 development consultations, 24 role-separated recordings. "
        "Descriptive comparison only; reserved cases excluded.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(rect=[0, 0.15, 1, 1])

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    assert not OUTPUT.exists()

    verification = json.loads(
        VERIFICATION.read_text(encoding="utf-8")
    )

    assert verification["models"] == 13
    assert verification["recordings"] == 24

    assert verification[
        "historical_recording_regressions"
    ] == 288

    assert verification[
        "official_interfaces_agree"
    ] is True

    assert verification[
        "reserved_evaluation_cases_used"
    ] is False

    lexical = read_csv(LEXICAL)
    medical = read_csv(MEDICAL)

    assert set(lexical) == set(medical) == set(NAMES)

    assert len(lexical) == 13
    expected_denominators = {"wer": 16474, "mwer": 797, "drug": 42, "dose": 10}
    for model, record in medical.items():
        for key, n in expected_denominators.items():
            assert int(record[f"{key}_reference"]) == n, (model, key)

    rows = []

    for model in lexical:

        l = lexical[model]
        m = medical[model]

        assert int(l["recordings"]) == 24
        assert int(m["recordings"]) == 24

        row = {
            "model": model,
            "display_name": NAMES[model],
            "recordings": 24,
            "project_wer": float(l["wer_pct"]),
            "project_cer": float(l["cer_pct"])
        }

        for key in ["wer", "mwer", "drug", "dose"]:

            metric = f"omi_{key}"

            row[metric] = float(
                m[f"{key}_pct"]
            )

            row[f"{metric}_errors"] = int(
                m[f"{key}_errors"]
            )

            row[f"{metric}_reference"] = int(
                m[f"{key}_reference"]
            )

        rows.append(row)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    metrics = [
        "project_wer",
        "project_cer",
        "omi_wer",
        "omi_mwer",
        "omi_drug",
        "omi_dose"
    ]

    for metric in metrics:

        for row in rows:

            row[f"{metric}_rank"] = 1 + sum(
                other[metric] < row[metric]
                for other in rows
            )

    rows.sort(
        key=lambda row: row["project_wer"]
    )

    with (
        OUTPUT / "asr_combined_model_summary_v4.csv"
    ).open(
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

    plot(
        rows,
        "project_wer",
        "Project-normalized Word Error Rate",
        "C01_project_wer"
    )

    plot(
        rows,
        "project_cer",
        "Project-normalized Character Error Rate",
        "C02_project_cer"
    )

    plot(
        rows,
        "omi_wer",
        "Omi Word Error Rate",
        "C03_omi_wer",
        16474
    )

    plot(
        rows,
        "omi_mwer",
        "Omi Medical Word Error Rate",
        "C04_omi_medical_wer",
        797
    )

    plot(
        rows,
        "omi_drug",
        "Omi Named-drug Error Rate",
        "C05_omi_drug_errors",
        42
    )

    plot(
        rows,
        "omi_dose",
        "Omi Medication-quantity Error Rate",
        "C06_omi_dose_errors",
        10
    )

    print("Models:", len(rows))
    print("Metrics:", len(metrics))
    print("Charts: 6")
    print("Formats: PNG and PDF")
    print("Saved:", OUTPUT)
    print("Reserved cases used: False")

    print("\nCOMBINED ASR VISUALIZATION: PASS")


if __name__ == "__main__":

    main()
