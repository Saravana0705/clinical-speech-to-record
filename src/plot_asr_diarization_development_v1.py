import csv
import hashlib
import json
import subprocess

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(
    "results/evaluation/asr_speaker_diarization_dev_v1"
)

OUTPUT = ROOT / "charts"

BLUE = "#417D9B"
GOLD = "#D39A38"
RED = "#C34D53"


def load_csv(name):

    path = ROOT / name

    with path.open(encoding="utf-8-sig", newline="") as file:

        return list(csv.DictReader(file))


def verify_inputs():

    evidence = json.loads(
        (ROOT / "verification_v1.json")
        .read_text(encoding="utf-8-sig")
    )

    for name, expected in evidence["output_sha256"].items():

        actual = hashlib.sha256(
            (ROOT / name).read_bytes()
        ).hexdigest()

        assert actual == expected, name

    assert not evidence["reserved_cases_used"]

    print("Evaluation input integrity: PASS")


def save(fig, name):

    path = OUTPUT / name

    assert not path.exists(), path

    assert subprocess.run(
        ["git", "check-ignore", "-q", path.as_posix()]
    ).returncode == 0

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", path)


def main():

    verify_inputs()

    pooled = load_csv("pooled_summary.csv")
    individual = load_csv("per_case.csv")

    assert len(pooled) == 4
    assert len(individual) == 12

    assert not OUTPUT.exists(), OUTPUT

    OUTPUT.mkdir(parents=True, exist_ok=False)

    labels = [
        f"{row['mode'].capitalize()} | "
        f"{float(row['collar_seconds']):g} s collar"
        for row in pooled
    ]

    colors = [
        BLUE if row["mode"] == "regular" else GOLD
        for row in pooled
    ]

    values = [
        float(row["der_percent"])
        for row in pooled
    ]

    footer = (
        "PriMock57: three development consultations; "
        "known two-speaker count; overlap included.\n"
        "Optimal speaker-label mapping; "
        "automatic doctor/patient identification not evaluated."
    )

    # D01: Pooled DER

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        labels, values, color=colors, height=0.55
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.2f}%" for v in values],
        padding=6
    )

    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_title("Pyannote pooled diarization error rate")
    ax.set_xlabel("DER (%) - lower is better")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(0.5, 0.015, footer, ha="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.10, 1, 1))

    save(fig, "D01_pooled_der_comparison.png")

    # D02: DER components

    fig, ax = plt.subplots(figsize=(12, 6))

    left = np.zeros(len(pooled))

    components = [
        ("missed_speech_seconds", "Missed speech", GOLD),
        ("speaker_confusion_seconds", "Speaker confusion", BLUE),
        ("false_alarm_seconds", "False alarm", RED)
    ]

    for field, label, color in components:

        component = np.array([
            100 * float(row[field])
            / float(row["reference_speaker_seconds"])
            for row in pooled
        ])

        ax.barh(
            labels,
            component,
            left=left,
            color=color,
            height=0.55,
            label=label
        )

        left += component

    for index, value in enumerate(left):

        ax.text(
            value + 0.25,
            index,
            f"{value:.2f}%",
            va="center"
        )

    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.25)
    ax.set_title("Diarization error component breakdown")
    ax.set_xlabel("Contribution to DER (percentage points)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=False
    )

    fig.text(0.5, 0.015, footer, ha="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.14, 1, 1))

    save(fig, "D02_der_error_components.png")

    # D03: Consultation-wise comparison

    cases = sorted({
        row["case_id"] for row in individual
    })

    x = np.arange(len(cases))

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6),
        sharey=True
    )

    maximum = max(
        float(row["der_percent"])
        for row in individual
    )

    for ax, collar in zip(axes, (0.0, 0.25)):

        for mode, color, offset in [
            ("regular", BLUE, -0.18),
            ("exclusive", GOLD, 0.18)
        ]:

            scores = []

            for case in cases:

                selected = [
                    row for row in individual
                    if row["case_id"] == case
                    and row["mode"] == mode
                    and float(row["collar_seconds"]) == collar
                ]

                assert len(selected) == 1

                scores.append(
                    float(selected[0]["der_percent"])
                )

            bars = ax.bar(
                x + offset,
                scores,
                width=0.34,
                color=color,
                label=mode.capitalize()
            )

            ax.bar_label(
                bars,
                labels=[f"{v:.2f}%" for v in scores],
                fontsize=9,
                padding=3
            )

        ax.set_title(f"Collar: {collar:g} seconds")
        ax.set_xticks(x, cases, rotation=20, ha="right")
        ax.set_ylim(0, maximum * 1.25)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("DER (%) - lower is better")

    handles, legend_labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.09),
        ncol=2,
        frameon=False
    )

    fig.suptitle("Diarization error by consultation")

    fig.text(0.5, 0.015, footer, ha="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.17, 1, 0.93))

    save(fig, "D03_consultation_der.png")

    assert len(list(OUTPUT.glob("*.png"))) == 3

    print("\nCharts generated: 3")
    print("Inference repeated: False")
    print("API requests submitted: 0")

    print("\nDIARIZATION VISUALIZATION: PASS")


if __name__ == "__main__":
    main()
