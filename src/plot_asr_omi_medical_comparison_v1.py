
import csv

from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/evaluation/"
    "asr_omi_medical_comparison_v1/detailed_v1/"
    "omi_medical_model_summary.csv"
)

OUTPUT = SOURCE.parent.parent / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

with SOURCE.open(
    encoding="utf-8-sig",
    newline=""
) as file:

    rows = list(csv.DictReader(file))

assert len(rows) == 10

LABELS = {
    "B0_Whisper_small_en": "Whisper small.en",
    "O1_Whisper_large_v3": "Whisper large-v3",
    "O2_Parakeet": "Parakeet TDT 0.6B v2",
    "O3_Qwen3_ASR_1_7B": "Qwen3-ASR 1.7B",
    "O18_Cohere_Transcribe_2": "Cohere Transcribe 2.0",
    "O19_Cohere_Nano": "Cohere Nano",
    "MedASR": "MedASR",
    "TranscribePsy2_0_6B": "TranscribePsy2 0.6B",
    "Granite_TurboCTC_470M": "Granite TurboCTC 470M",
    "Canary_Qwen_2_5B": "Canary-Qwen 2.5B"
}

METRICS = [
    (
        "wer",
        "General Word Error Rate",
        "O01_omi_general_wer"
    ),
    (
        "mwer",
        "Medical Word Error Rate",
        "O02_omi_medical_wer"
    ),
    (
        "drug",
        "Named-drug error rate",
        "O03_omi_drug_errors"
    ),
    (
        "dose",
        "Medication-quantity wrong or missing rate",
        "O04_omi_dose_errors"
    )
]

for prefix, title, filename in METRICS:

    metric = f"{prefix}_pct"

    ranked = sorted(
        rows,
        key=lambda row: float(row[metric])
    )

    values = [
        float(row[metric])
        for row in ranked
    ]

    names = [
        LABELS[row["model"]]
        for row in ranked
    ]

    totals = {
        int(row[f"{prefix}_reference"])
        for row in ranked
    }

    assert len(totals) == 1

    denominator = next(iter(totals))

    colors = []

    for row in ranked:

        if row["model"] == "B0_Whisper_small_en":
            colors.append("#64748B")

        elif float(row[metric]) == min(values):
            colors.append("#21836C")

        else:
            colors.append("#4D7DA7")

    fig, ax = plt.subplots(figsize=(12, 6.8))

    bars = ax.barh(
        names,
        values,
        color=colors
    )

    ax.invert_yaxis()

    ax.set_title(
        title,
        fontsize=17,
        pad=18
    )

    ax.set_xlabel("Error rate (%)")
    ax.set_xlim(0, max(values) * 1.30)

    ax.grid(
        axis="x",
        alpha=0.20
    )

    ax.set_axisbelow(True)

    for bar, value, row in zip(
        bars,
        values,
        ranked
    ):

        ax.text(
            value + max(values) * 0.014,
            bar.get_y() + bar.get_height() / 2,
            (
                f"{value:.2f}% "
                f'({row[f"{prefix}_errors"]}/{denominator})'
            ),
            va="center",
            fontsize=10
        )

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "Omi reference scorer; 12 development consultations, "
        "24 role-separated recordings; lower is better.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=[0, 0.05, 0.98, 1]
    )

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

    print("Created:", filename)

print("\nOMI MEDICAL ASR COMPARISON PLOTS: READY")
