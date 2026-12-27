import csv

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path


ROOT = Path(
    "results/evaluation/"
    "asr_clinical_span_comparison_v2"
)

CHARTS = ROOT / "charts"

CHARTS.mkdir(exist_ok=True)


def read_csv(name):

    with (ROOT / name).open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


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
    "Canary_Qwen_2_5B": "Canary-Qwen 2.5B",
    "Deepgram_Nova3_Medical": "Deepgram Nova-3 Medical",
    "Azure_MAI_Transcribe_2_5": "Azure MAI-Transcribe-2.5"
}


def save(fig, name):

    fig.savefig(
        CHARTS / f"{name}.png",
        dpi=180,
        bbox_inches="tight"
    )

    fig.savefig(
        CHARTS / f"{name}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Created:", name)


plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

rows = read_csv(
    "clinical_span_model_summary.csv"
)

assert len(rows) == 12

rows.sort(
    key=lambda row: float(row["csra_pct"]),
    reverse=True
)

names = [LABELS[row["model"]] for row in rows]

values = [float(row["csra_pct"]) for row in rows]

colors = [
    "#D39A38"
    if row["model"] in {
            "Deepgram_Nova3_Medical",
            "Azure_MAI_Transcribe_2_5"
        }
    else "#64748B"
    if row["model"] == "B0_Whisper_small_en"
    else "#487DAA"
    for row in rows
]

fig, ax = plt.subplots(figsize=(12, 8))

bars = ax.barh(
    names,
    values,
    color=colors
)

ax.invert_yaxis()

ax.set_xlim(0, 105)

ax.set_xlabel("Correct clinical spans (%)")

ax.set_title(
    "Clinical Span Recognition Accuracy",
    pad=15
)

ax.set_axisbelow(True)

ax.grid(axis="x", alpha=0.2)

for bar, row in zip(bars, rows):

    ax.text(
        bar.get_width() + 1,
        bar.get_y() + bar.get_height() / 2,
        (
            f'{float(row["csra_pct"]):.2f}% '
            f'({row["correct_spans"]}/253)'
        ),
        va="center",
        fontsize=10
    )

fig.text(
    0.5,
    0.01,
    "253 clinical spans; three development consultations. "
    "Higher is better.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.035, 1, 1])

save(fig, "C01_clinical_span_recognition")


comparison = read_csv(
    "lexical_vs_clinical_comparison_v2.csv"
)

fig, ax = plt.subplots(figsize=(13, 8))

markers = {
    "Deepgram_Nova3_Medical": "<",
    "Azure_MAI_Transcribe_2_5": ">",
    "B0_Whisper_small_en": "X",
    "O1_Whisper_large_v3": "v",
    "O2_Parakeet": "^",
    "O3_Qwen3_ASR_1_7B": "D",
    "O18_Cohere_Transcribe_2": "o",
    "O19_Cohere_Nano": "s",
    "MedASR": "P",
    "TranscribePsy2_0_6B": "*",
    "Granite_TurboCTC_470M": "h",
    "Canary_Qwen_2_5B": "p"
}

for row in comparison:

    x = float(row["subset_wer_pct"])
    y = float(row["csra_pct"])

    name = LABELS[row["model"]]

    color = (
        "#D39A38"
        if row["model"] in {
            "Deepgram_Nova3_Medical",
            "Azure_MAI_Transcribe_2_5"
        }
        else "#64748B"
        if row["model"] == "B0_Whisper_small_en"
        else "#487DAA"
    )

    ax.scatter(
        x,
        y,
        color=color,
        marker=markers[row["model"]],
        s=95,
        edgecolors="white",
        linewidths=0.6,
        label=name
    )

ax.set_xlabel("Subset word error rate (%)")

ax.set_ylabel("Clinical Span Recognition Accuracy (%)")

ax.set_title(
    "General transcription error versus clinical recognition"
)

ax.grid(alpha=0.18)

ax.legend(
    loc="upper right",
    fontsize=9
)

fig.text(
    0.5,
    0.01,
    "Identical three-consultation subset; "
    "descriptive comparison only.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.035, 1, 1])

save(fig, "C02_wer_vs_csra")


categories = read_csv(
    "clinical_span_category_summary.csv"
)

labels = [
    "SYMPTOM",
    "CONDITION",
    "SOCIAL_HISTORY",
    "PROCEDURE",
    "NEGATION",
    "ANATOMY",
    "MEDICATION",
    "DURATION",
    "ALLERGY",
    "FAMILY_HISTORY",
    "MEASUREMENT",
    "DOSAGE"
]

model_ids = [
    row["model"] for row in rows
]

lookup = {
    (row["model"], row["category"]): row
    for row in categories
}

matrix = [
    [
        float(
            lookup[(model, category)]["csra_pct"]
        )
        for category in labels
    ]
    for model in model_ids
]

fig, ax = plt.subplots(figsize=(16, 9))

heatmap = ax.imshow(
    matrix,
    cmap="YlGn",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    range(len(labels)),
    [
        category.replace("_", " ").title()
        + "\n(n="
        + lookup[(model_ids[0], category)]["clinical_spans"]
        + ")"
        for category in labels
    ],
    rotation=45,
    ha="right"
)

ax.set_yticks(
    range(len(model_ids)),
    [LABELS[model] for model in model_ids]
)

for i, line in enumerate(matrix):

    for j, value in enumerate(line):

        ax.text(
            j,
            i,
            f"{value:.0f}",
            ha="center",
            va="center",
            color="white" if value >= 75 else "black",
            fontsize=9
        )

fig.colorbar(
    heatmap,
    ax=ax,
    label="CSRA (%)"
)

ax.set_title(
    "Clinical recognition by information category",
    pad=15
)

fig.text(
    0.5,
    0.01,
    "Very small category denominators, particularly dosage "
    "and measurements, require cautious interpretation.",
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.035, 1, 1])

save(fig, "C03_clinical_category_heatmap")

print("\nCLINICAL COMPARISON CHARTS: COMPLETE")