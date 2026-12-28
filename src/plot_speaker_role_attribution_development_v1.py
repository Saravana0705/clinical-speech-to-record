import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ASR = Path("results/asr")
EVAL = Path("results/evaluation")

OUTPUT = (
    EVAL
    / "cohere_pyannote_role_attribution_dev_v1"
    / "charts"
)

CASES = [
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
]

MODES = ["exclusive", "regular"]

BLUE = "#3D7896"
GOLD = "#D49B36"
GREEN = "#428A68"
RED = "#BD5055"
GREY = "#A0A8B3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})


def load_verified(root, name):

    manifest = json.loads(
        (root / "evidence_sha256.json")
        .read_text(encoding="utf-8-sig")
    )

    for filename, expected in manifest.items():

        actual = hashlib.sha256(
            (root / filename).read_bytes()
        ).hexdigest()

        assert actual == expected, filename

    assert name in manifest

    print(name, "| Evidence integrity: PASS")

    return json.loads(
        (root / name).read_text(
            encoding="utf-8-sig"
        )
    )


def save_chart(fig, name, footer, bottom=0.17):

    fig.text(
        0.5, 0.025, footer,
        ha="center",
        va="bottom",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, bottom, 1, 0.98]
    )

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )

        print("Created:", path.name)

    plt.close(fig)


def style_axis(ax):

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def main():

    alignment = load_verified(
        ASR / "cohere_pyannote_alignment_dev_v1",
        "alignment_summary_v1.json"
    )

    roles = load_verified(
        ASR / "cohere_pyannote_role_attribution_dev_v1",
        "role_attribution_summary_v1.json"
    )

    evaluation = load_verified(
        EVAL / "cohere_pyannote_role_attribution_dev_v1",
        "evaluation_summary_v1.json"
    )

    wer = load_verified(
        EVAL / "cohere_pyannote_role_constrained_wer_dev_v1",
        "role_constrained_wer_summary_v1.json"
    )

    assert evaluation["reserved_cases_used"] is False
    assert wer["reserved_cases_used"] is False
    assert evaluation["predictions_modified"] is False
    assert wer["predictions_modified"] is False

    temporal_cases = {
        row["case_id"]: row
        for row in evaluation["recording_results"]
    }

    wer_cases = {
        row["case_id"]: row
        for row in wer["recording_results"]
    }

    assert set(temporal_cases) == set(CASES)
    assert set(wer_cases) == set(CASES)

    for mode in MODES:

        a = alignment["pooled"][mode]
        r = roles["pooled"][mode]

        assert a["word_count"] == 4598
        assert r["word_count"] == 4598

        assert (
            a["assigned_words"]
            + a["unknown_words"]
            == a["word_count"]
        )

        assert (
            r["doctor_words"]
            + r["patient_words"]
            + r["unknown_words"]
            == r["word_count"]
        )

    primary = evaluation["pooled"]["exclusive"]
    metrics = primary["temporal_role_agreement"]

    assert (
        metrics["correct"]
        + metrics["incorrect"]
        + metrics["unknown"]
        == metrics["evaluable"]
    )

    assert (
        metrics["evaluable"]
        + metrics["outside_reference"]
        + metrics["ambiguous_reference_overlap"]
        + metrics["insufficient_reference_coverage"]
        == metrics["word_entries"]
    )

    assert not OUTPUT.exists(), (
        "Chart directory already exists."
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    # S01: Assignment coverage

    fig, ax = plt.subplots(figsize=(11, 5))

    labels = [
        "Anonymous speaker",
        "Clinical speaker role"
    ]

    positions = np.arange(len(labels))
    height = 0.30

    for index, mode in enumerate(MODES):

        a = alignment["pooled"][mode]
        r = roles["pooled"][mode]

        values = [
            a["assignment_coverage_percent"],
            r["semantic_role_coverage_percent"]
        ]

        assigned = [
            a["assigned_words"],
            r["doctor_words"] + r["patient_words"]
        ]

        y = positions + (
            -height / 2 if index == 0
            else height / 2
        )

        bars = ax.barh(
            y,
            values,
            height=height,
            color=[BLUE, GOLD][index],
            label=mode.capitalize()
        )

        for bar, value, count in zip(
            bars, values, assigned
        ):

            ax.text(
                value + 0.7,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}% ({count:,})",
                va="center",
                fontsize=10
            )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xticks(np.arange(0, 101, 20))

    ax.set_xlabel(
        "Assigned ASR word entries (%)"
    )

    ax.set_title(
        "Anonymous speaker and clinical role assignment coverage"
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.13),
        ncol=2,
        frameon=False
    )

    style_axis(ax)

    save_chart(
        fig,
        "S01_speaker_assignment_coverage",
        "Three development consultations; 4,598 ASR word entries.\n"
        "Coverage measures whether a label was assigned, "
        "not whether it was correct.",
        bottom=0.23
    )

    # S02: Temporal role agreement

    rows = [
        temporal_cases[case]["modes"]["exclusive"]
        ["temporal_role_agreement"]
        for case in CASES
    ] + [metrics]

    positions = np.arange(len(rows))

    labels = CASES + ["Pooled"]

    fig, ax = plt.subplots(figsize=(12, 6))

    left = np.zeros(len(rows))

    categories = [
        ("correct", GREEN, "Correct"),
        ("incorrect", RED, "Incorrect"),
        ("unknown", GREY, "Unknown")
    ]

    for key, color, label in categories:

        values = np.array([
            100 * row[key] / row["evaluable"]
            for row in rows
        ])

        ax.barh(
            positions,
            values,
            left=left,
            height=0.55,
            color=color,
            label=label
        )

        for index, value in enumerate(values):

            if value >= 10:

                ax.text(
                    left[index] + value / 2,
                    index,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=(
                        "white" if key != "unknown"
                        else "black"
                    )
                )

        left += values

    for index, row in enumerate(rows):

        ax.text(
            102,
            index,
            (
                f'{row["correct"]:,} / '
                f'{row["incorrect"]:,} / '
                f'{row["unknown"]:,}'
            ),
            va="center",
            fontsize=10
        )

    ax.set_yticks(
        positions,
        [
            f'{label} (n={row["evaluable"]:,})'
            for label, row in zip(labels, rows)
        ]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 132)
    ax.set_xticks(np.arange(0, 101, 20))

    ax.set_xlabel(
        "Reference-evaluable ASR word entries (%)"
    )

    ax.set_title(
        "Automatic clinical role attribution outcomes"
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.13),
        ncol=3,
        frameon=False
    )

    style_axis(ax)

    save_chart(
        fig,
        "S02_temporal_role_agreement",
        "Exclusive diarization; counts at right show "
        "correct / incorrect / unknown.\n"
        f'{metrics["evaluable"]:,} of '
        f'{metrics["word_entries"]:,} ASR word entries '
        "were reference-evaluable.",
        bottom=0.23
    )

    # S03: Role confusion matrix

    matrix = primary["confusion_matrix"]

    counts = np.array([
        [
            matrix[role][prediction]
            for prediction in [
                "doctor", "patient", "UNKNOWN"
            ]
        ]
        for role in ["doctor", "patient"]
    ])

    assert counts.sum() == metrics["evaluable"]
    assert np.trace(counts[:, :2]) == metrics["correct"]
    assert counts[:, 2].sum() == metrics["unknown"]

    percentages = (
        counts / counts.sum(axis=1, keepdims=True)
        * 100
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))

    image = ax.imshow(
        percentages,
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    for row in range(2):

        for col in range(3):

            value = percentages[row, col]

            ax.text(
                col,
                row,
                f"{counts[row, col]:,}\n({value:.2f}%)",
                ha="center",
                va="center",
                fontsize=13,
                color="white" if value > 55 else "black"
            )

    ax.set_xticks(
        [0, 1, 2],
        ["Doctor", "Patient", "Unknown"]
    )

    ax.set_yticks(
        [0, 1],
        ["Doctor", "Patient"]
    )

    ax.set_xlabel("Predicted clinical role")
    ax.set_ylabel("Reference clinical role")
    ax.set_title("Clinical speaker-role confusion matrix")

    colorbar = fig.colorbar(
        image, ax=ax, shrink=0.85
    )

    colorbar.set_label("Percentage within reference role")

    save_chart(
        fig,
        "S03_role_confusion_matrix",
        "Exclusive diarization; 4,095 reference-evaluable "
        "ASR word entries.\n"
        "Reference roles derived from annotated "
        "utterance intervals.",
        bottom=0.16
    )

    # S04: Role-constrained WER

    def get_wer(rows, mode, condition):

        matches = [
            row for row in rows
            if row["mode"] == mode
            and row["condition"] == condition
        ]

        assert len(matches) == 1

        row = matches[0]
        c = row["counts"]

        assert (
            c["substitutions"]
            + c["deletions"]
            + c["insertions"]
            == c["word_errors"]
        )

        expected = (
            100 * c["word_errors"]
            / c["reference_words"]
        )

        assert abs(
            expected - row["role_constrained_wer_percent"]
        ) < 0.000001

        return expected

    conditions = [
        "automatic",
        "reference_derived"
    ]

    labels = CASES + [
        "Pooled - exclusive",
        "Pooled - regular"
    ]

    values_by_condition = {}

    for condition in conditions:

        values_by_condition[condition] = [
            get_wer(
                wer_cases[case]["results"],
                "exclusive",
                condition
            )
            for case in CASES
        ] + [
            get_wer(wer["pooled"], mode, condition)
            for mode in MODES
        ]

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = np.arange(len(labels))
    height = 0.32

    for index, condition in enumerate(conditions):

        values = values_by_condition[condition]

        y = positions + (
            -height / 2 if index == 0
            else height / 2
        )

        bars = ax.barh(
            y,
            values,
            height=height,
            color=[BLUE, GOLD][index],
            label=[
                "Automatic role assignment",
                "Reference-derived mapping (diagnostic)"
            ][index]
        )

        for bar, value in zip(bars, values):

            ax.text(
                value + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}%",
                va="center",
                fontsize=10
            )

    max_value = max(
        max(values)
        for values in values_by_condition.values()
    )

    ax.set_xlim(0, max_value * 1.15)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Role-constrained WER (%) - lower is better"
    )

    ax.set_title(
        "Role-constrained WER by clinical role assignment method"
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.13),
        ncol=2,
        frameon=False,
        fontsize=10
    )

    style_axis(ax)

    save_chart(
        fig,
        "S04_role_constrained_wer",
        "Per-consultation results use exclusive diarization; day3 role mapping abstained.\n"
        "Unknown normalized words count as insertions; "
        "role-constrained WER may exceed 100%.\n"
        "Reference-derived mapping is diagnostic only "
        "and is not ordinary transcription WER.",
        bottom=0.23
    )

    assert len(list(OUTPUT.glob("*.png"))) == 4
    assert len(list(OUTPUT.glob("*.pdf"))) == 4

    print("\nCharts generated: 4")
    print("PNG files: 4")
    print("PDF files: 4")
    print("Reserved cases used: False")
    print("New model inference: False")
    print("API requests submitted: 0")

    print("\nSPEAKER ROLE ATTRIBUTION PLOTS: PASS")


if __name__ == "__main__":
    main()
