import argparse
import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path("results/evaluation")

RULE_ROOT = (
    ROOT / "cohere_pyannote_role_attribution_dev_v1"
)

WER_ROOT = (
    ROOT / "cohere_pyannote_role_constrained_wer_dev_v1"
)

LLM_ROOT = (
    ROOT / "cohere_pyannote_llm_role_attribution_dev_v1"
)

OUTPUT = LLM_ROOT / "charts"

CASES = [
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
]

BLUE = "#3D7893"
GOLD = "#D49B37"
GREEN = "#40866B"
RED = "#BD5055"
GRAY = "#A0A5B1"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "savefig.dpi": 300
})


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verified_summary(root, name):

    path = root / name

    manifest = read_json(
        root / "evidence_sha256.json"
    )

    assert sha256(path) == manifest[name], (
        f"Evidence integrity failed: {path}"
    )

    print(name, "| Evidence integrity: PASS")

    return read_json(path)


def save_chart(fig, name):

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{name}.{extension}"

        assert not path.exists()

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Created:", path.name)

    plt.close(fig)


def finish_chart(fig, ax, caption, legend_columns=2):

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()

    fig.subplots_adjust(
        left=0.29,
        right=0.97,
        top=0.88,
        bottom=0.30
    )

    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.13),
        ncol=legend_columns,
        frameon=False
    )

    fig.text(
        0.5,
        0.035,
        caption,
        ha="center",
        va="bottom",
        fontsize=9
    )


def grouped_chart(
    labels,
    before,
    after,
    title,
    xlabel,
    caption,
    name,
    xmax
):

    fig, ax = plt.subplots(figsize=(13, 7))

    positions = list(range(len(labels)))

    height = 0.32

    for values, offset, color, label in [
        (before, -height / 2, BLUE, "Rule-based"),
        (after, height / 2, GOLD, "Qwen2.5 3B")
    ]:

        bars = ax.barh(
            [x + offset for x in positions],
            values,
            height=height,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in values],
            padding=4,
            fontsize=10
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    ax.set_xlim(0, xmax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)

    finish_chart(fig, ax, caption)

    save_chart(fig, name)


def outcomes_chart(rule_cases, llm_cases, rule, llm):

    labels = []
    metrics = []

    for case in CASES:

        labels.extend([
            f"{case} | Rule",
            f"{case} | LLM"
        ])

        metrics.extend([
            rule_cases[case]["modes"]["exclusive"][
                "temporal_role_agreement"
            ],
            llm_cases[case]["modes"]["exclusive"][
                "temporal_role_agreement"
            ]
        ])

    labels.extend([
        "Pooled | Rule",
        "Pooled | LLM"
    ])

    metrics.extend([
        rule["pooled"]["exclusive"][
            "temporal_role_agreement"
        ],
        llm["pooled"]["exclusive"][
            "temporal_role_agreement"
        ]
    ])

    fig, ax = plt.subplots(figsize=(14, 8))

    positions = list(range(len(labels)))
    left = [0.0] * len(labels)

    for field, color, legend in [
        ("correct", GREEN, "Correct"),
        ("incorrect", RED, "Incorrect"),
        ("unknown", GRAY, "Unknown")
    ]:

        values = [
            100 * row[field] / row["evaluable"]
            for row in metrics
        ]

        ax.barh(
            positions,
            values,
            left=left,
            height=0.66,
            color=color,
            label=legend
        )

        for i, value in enumerate(values):

            if value >= 8:

                ax.text(
                    left[i] + value / 2,
                    i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color=(
                        "black" if field == "unknown"
                        else "white"
                    ),
                    fontsize=10
                )

        left = [
            a + b for a, b in zip(left, values)
        ]

    for i, row in enumerate(metrics):

        counts = " / ".join(
            f"{row[field]:,}"
            for field in [
                "correct", "incorrect", "unknown"
            ]
        )

        ax.text(
            102,
            i,
            counts,
            va="center",
            fontsize=10
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 130)
    ax.set_xticks(range(0, 101, 20))

    ax.set_title(
        "Clinical speaker-role attribution outcomes"
    )

    ax.set_xlabel(
        "Reference-evaluable ASR word entries (%)"
    )

    finish_chart(
        fig,
        ax,
        (
            "Exclusive diarization; three development consultations.\n"
            "Counts at right: correct / incorrect / unknown.\n"
            "4,095 of 4,598 ASR word entries were reference-evaluable."
        ),
        legend_columns=3
    )

    save_chart(
        fig,
        "L02_clinical_role_attribution_outcomes"
    )


def select_wer(rows, mode, condition):

    matching = [
        row for row in rows
        if row["mode"] == mode
        and row["condition"] == condition
    ]

    assert len(matching) == 1

    return matching[0]["role_constrained_wer_percent"]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    rule = verified_summary(
        RULE_ROOT,
        "evaluation_summary_v1.json"
    )

    wer = verified_summary(
        WER_ROOT,
        "role_constrained_wer_summary_v1.json"
    )

    llm = verified_summary(
        LLM_ROOT,
        "evaluation_summary_v1.json"
    )

    assert llm["baseline_reproduction"] == "PASS"

    assert llm["reserved_cases_used"] is False
    assert llm["predictions_modified"] is False

    assert sha256(
        RULE_ROOT / "evaluation_summary_v1.json"
    ) == llm["rule_baseline_summary_sha256"]

    assert sha256(
        WER_ROOT / "role_constrained_wer_summary_v1.json"
    ) == llm["wer_baseline_summary_sha256"]

    rule_cases = {
        row["case_id"]: row
        for row in rule["recording_results"]
    }

    llm_cases = {
        row["case_id"]: row
        for row in llm["recording_results"]
    }

    wer_cases = {
        row["case_id"]: row
        for row in wer["recording_results"]
    }

    assert set(rule_cases) == set(CASES)
    assert set(llm_cases) == set(CASES)
    assert set(wer_cases) == set(CASES)

    for mode in ["exclusive", "regular"]:

        baseline = rule["pooled"][mode][
            "temporal_role_agreement"
        ]

        candidate = llm["pooled"][mode][
            "temporal_role_agreement"
        ]

        assert baseline["evaluable"] == 4095
        assert candidate["evaluable"] == 4095

        assert baseline["word_entries"] == 4598
        assert candidate["word_entries"] == 4598

        assert [
            baseline[k]
            for k in ["correct", "incorrect", "unknown"]
        ] == [3466, 43, 586]

        assert [
            candidate[k]
            for k in ["correct", "incorrect", "unknown"]
        ] == [4043, 43, 9]

    baseline = rule["pooled"]["exclusive"][
        "temporal_role_agreement"
    ]

    candidate = llm["pooled"]["exclusive"][
        "temporal_role_agreement"
    ]

    fields = [
        "overall_agreement_percent",
        "known_role_coverage_percent",
        "known_role_agreement_percent"
    ]

    performance_before = [
        baseline[field] for field in fields
    ]

    performance_after = [
        candidate[field] for field in fields
    ]

    wer_before = []
    wer_after = []

    for case in CASES:

        wer_before.append(
            select_wer(
                wer_cases[case]["results"],
                "exclusive",
                "automatic"
            )
        )

        wer_after.append(
            llm_cases[case]["modes"]["exclusive"][
                "role_constrained_wer"
            ]["wer_percent"]
        )

    for mode in ["exclusive", "regular"]:

        wer_before.append(
            select_wer(
                wer["pooled"],
                mode,
                "automatic"
            )
        )

        wer_after.append(
            llm["pooled"][mode][
                "role_constrained_wer_percent"
            ]
        )

    assert round(wer_before[2], 2) == 202.02
    assert round(wer_after[2], 2) == 10.61

    print("\nConsultations:", len(CASES))
    print("Performance metrics: PASS")
    print("Role-constrained WER inputs: PASS")
    print("Reserved cases used: False")
    print("New inference required: False")

    assert not OUTPUT.exists(), (
        "Chart directory already exists. Do not overwrite."
    )

    if not args.execute:

        print("\nPLOTTING DRY RUN: PASS")
        return

    OUTPUT.mkdir(parents=True, exist_ok=False)

    grouped_chart(
        [
            "Overall temporal agreement",
            "Known-role coverage",
            "Agreement among assigned entries"
        ],
        performance_before,
        performance_after,
        "Clinical speaker-role attribution performance",
        "Percentage (%) - higher is better",
        (
            "Exclusive diarization; three development consultations.\n"
            "Overall agreement and coverage use all 4,095 reference-evaluable entries.\n"
            "Conditional agreement uses only assigned entries: Rule n=3,509; LLM n=4,086."
        ),
        "L01_clinical_role_attribution_performance",
        115
    )

    outcomes_chart(
        rule_cases,
        llm_cases,
        rule,
        llm
    )

    grouped_chart(
        CASES + [
            "Pooled - exclusive",
            "Pooled - regular"
        ],
        wer_before,
        wer_after,
        "Role-constrained WER by clinical role identification method",
        "Role-constrained WER (%) - lower is better",
        (
            "Per-consultation results use exclusive diarization.\n"
            "Rule-based role mapping abstained for day3_consultation06.\n"
            "Unknown normalized words count as insertions; this metric can exceed 100%."
        ),
        "L03_role_constrained_wer_comparison",
        230
    )

    png_files = list(OUTPUT.glob("*.png"))
    pdf_files = list(OUTPUT.glob("*.pdf"))

    assert len(png_files) == 3
    assert len(pdf_files) == 3

    print("\nPNG files:", len(png_files))
    print("PDF files:", len(pdf_files))
    print("New model inference: False")
    print("External API requests: 0")

    print("\nROLE METHOD COMPARISON PLOTS: PASS")


if __name__ == "__main__":

    main()
