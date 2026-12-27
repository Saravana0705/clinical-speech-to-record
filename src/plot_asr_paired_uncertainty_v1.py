"""Visualize exploratory paired ASR bootstrap intervals."""

import csv
import json
import hashlib

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(
    "results/evaluation/asr_paired_uncertainty_v1"
)

OUTPUT = ROOT / "charts"

BASELINE = "B0_Whisper_small_en"
LEADER = "O18_Cohere_Transcribe_2"

LABELS = {
    "B0_Whisper_small_en": "Whisper small.en",
    "O1_Whisper_large_v3": "Whisper large-v3",
    "O2_Parakeet": "Parakeet TDT v2",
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

API_MODELS = {
    "Deepgram_Nova3_Medical",
    "Azure_MAI_Transcribe_2_5",
    "Speechmatics_Oak_1"
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def color(model):

    if model == BASELINE:
        return "#788196"

    if model in API_MODELS:
        return "#D29A36"

    return "#437E9E"


def plot(rows, comparator, stem, focused=False):

    selected = [
        row for row in rows
        if row["comparator"] == comparator
    ]

    assert len(selected) == 12

    if focused:

        selected = [
            row for row in selected
            if row["model"] != "MedASR"
        ]

    selected.sort(
        key=lambda row: float(
            row["difference_pp"]
        )
    )

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    for position, row in enumerate(selected):

        model = row["model"]

        estimate = float(row["difference_pp"])
        lower = float(row["bootstrap_lower_pp"])
        upper = float(row["bootstrap_upper_pp"])

        ax.hlines(
            position,
            lower,
            upper,
            color=color(model),
            linewidth=2.2
        )

        ax.plot(
            estimate,
            position,
            "o",
            color=color(model),
            markersize=7
        )

    ax.axvline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1.3
    )

    ax.set_yticks(
        range(len(selected)),
        [
            LABELS[row["model"]]
            for row in selected
        ]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "WER difference (percentage points) "
        "- negative is better"
    )

    title = (
        "Paired WER differences versus "
        + LABELS[comparator]
    )

    if focused:
        title += "\nDetail view excluding MedASR"

    ax.set_title(
        title,
        fontsize=15,
        pad=15
    )

    ax.grid(
        axis="x",
        alpha=0.20
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = (
        "Points: pooled WER differences; "
        "lines: 95% percentile bootstrap intervals.\n"
        "12 development consultations; "
        "20,000 paired resamples; "
        "exploratory, unadjusted intervals."
    )

    fig.text(
        0.5,
        0.035,
        note,
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.10, 1, 0.98]
    )

    for extension in ["png", "svg"]:

        path = OUTPUT / f"{stem}.{extension}"

        fig.savefig(
            path,
            dpi=200,
            bbox_inches="tight"
        )

        print("Created:", path.name)

    plt.close(fig)


def main():

    assert not OUTPUT.exists()

    evidence = json.loads(
        (ROOT / "verification_v1.json")
        .read_text(encoding="utf-8-sig")
    )

    assert evidence["status"] == "PASS"

    assert (
        evidence["reserved_evaluation_cases_used"]
        is False
    )

    for filename, digest in (
        evidence["output_sha256"].items()
    ):

        assert sha256(ROOT / filename) == digest

    with (
        ROOT / "paired_wer_bootstrap_v1.csv"
    ).open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 24

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    plot(rows, BASELINE, "U01_vs_baseline_full")

    plot(
        rows,
        BASELINE,
        "U02_vs_baseline_detail",
        focused=True
    )

    plot(rows, LEADER, "U03_vs_cohere_full")

    plot(
        rows,
        LEADER,
        "U04_vs_cohere_detail",
        focused=True
    )

    files = sorted(OUTPUT.glob("*"))

    assert len(files) == 8

    manifest = {
        "status": "PASS",
        "figures": 4,
        "figure_files": 8,
        "input_sha256": sha256(
            ROOT / "paired_wer_bootstrap_v1.csv"
        ),
        "files": {
            path.name: sha256(path)
            for path in files
        },
        "api_requests_submitted": 0,
        "reserved_evaluation_cases_used": False
    }

    with (
        OUTPUT / "figure_verification_v1.json"
    ).open("x", encoding="utf-8") as file:

        json.dump(manifest, file, indent=2)

    print("\nPAIRED UNCERTAINTY VISUALIZATION: PASS")


if __name__ == "__main__":
    main()
