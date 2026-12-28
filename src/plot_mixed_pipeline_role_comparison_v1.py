"""Visualize frozen mixed-audio development evaluation results."""

import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(
    "results/evaluation/"
    "mixed_pipeline_role_comparison_dev_v1"
)

OUTPUT = ROOT / "charts"

BLUE = "#417D9D"
GOLD = "#D49B37"
GREEN = "#3D856C"
GREY = "#9097A5"
RED = "#B94E55"

COHERE = "Cohere + Pyannote + Hybrid"
AZURE = "Azure MAI 2.5 + Hybrid"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "figure.titlesize": 16,
    "legend.fontsize": 10,
    "axes.axisbelow": True,
    "pdf.fonttype": 42
})


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def verify_evidence():

    manifest = read_json(
        ROOT / "evidence_sha256.json"
    )

    for name, expected in manifest.items():

        assert sha256(ROOT / name) == expected

        print(name, "| Evidence integrity: PASS")

    return manifest


def save(fig, name):

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{name}.{extension}"

        assert not path.exists()

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
            facecolor="white"
        )

        print("Created:", path.name)

    plt.close(fig)


def finish_horizontal(fig, ax, caption):

    ax.grid(axis="x", alpha=0.2)

    fig.subplots_adjust(
        left=0.30,
        right=0.96,
        top=0.88,
        bottom=0.25
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.13),
        ncol=2,
        frameon=False
    )

    fig.text(
        0.5, 0.035,
        caption,
        ha="center",
        va="bottom",
        fontsize=10
    )


def plot_quality(pooled):

    keys = [
        "overall_agreement_percent",
        "known_role_coverage_percent",
        "known_role_agreement_percent"
    ]

    labels = [
        "Overall temporal agreement",
        "Known-role coverage",
        "Agreement among assigned entries"
    ]

    y = np.arange(len(labels))
    height = 0.30

    fig, ax = plt.subplots(figsize=(13, 6))

    for condition, label, color, offset in [
        ("cohere_hybrid", COHERE, BLUE, -height / 2),
        ("azure_hybrid", AZURE, GOLD, height / 2)
    ]:

        temporal = pooled[condition][
            "temporal_role_agreement"
        ]

        values = [temporal[key] for key in keys]

        bars = ax.barh(
            y + offset,
            values,
            height=height,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in values],
            padding=4
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xticks(np.arange(0, 101, 20))

    ax.set_title(
        "Mixed-audio clinical speaker-role attribution"
    )

    ax.set_xlabel(
        "Percentage (%) - higher is better"
    )

    finish_horizontal(
        fig, ax,
        "Three development consultations; Cohere uses exclusive "
        "Pyannote diarization.\n"
        "Reference-evaluable ASR entries: Cohere n=4,095; "
        "Azure n=4,130.\n"
        "Conditional agreement includes only assigned, "
        "reference-evaluable entries."
    )

    save(fig, "M01_pipeline_role_attribution_performance")


def plot_wer(summary):

    rows = summary["recording_results"]
    pooled = summary["pooled"]

    labels = [
        row["case_id"] for row in rows
    ] + ["Pooled"]

    y = np.arange(len(labels))
    height = 0.30

    fig, ax = plt.subplots(figsize=(12, 6))

    all_values = []

    for condition, label, color, offset in [
        ("cohere_hybrid", COHERE, BLUE, -height / 2),
        ("azure_hybrid", AZURE, GOLD, height / 2)
    ]:

        values = [
            row["conditions"][condition][
                "role_constrained_wer"
            ]["wer_percent"]
            for row in rows
        ]

        values.append(
            pooled[condition][
                "role_constrained_wer"
            ]["wer_percent"]
        )

        all_values.extend(values)

        bars = ax.barh(
            y + offset,
            values,
            height=height,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in values],
            padding=4
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(all_values) * 1.22)

    ax.set_title(
        "Role-constrained WER by mixed-audio pipeline"
    )

    ax.set_xlabel(
        "Role-constrained WER (%) - lower is better"
    )

    finish_horizontal(
        fig, ax,
        "Three development consultations; 4,647 pooled "
        "normalized reference words.\n"
        "Unknown normalized words count as insertions. "
        "This metric is not ordinary transcription WER."
    )

    save(fig, "M02_pipeline_role_constrained_wer")


def plot_azure_sensitivity(pooled):

    conditions = [
        "azure_rule",
        "azure_hybrid",
        "azure_strict"
    ]

    labels = [
        "Rule-based",
        "Hybrid",
        "Strict two-speaker"
    ]

    colors = [BLUE, GREEN, GREY]

    agreement = [
        pooled[c]["temporal_role_agreement"][
            "overall_agreement_percent"
        ]
        for c in conditions
    ]

    wer = [
        pooled[c]["role_constrained_wer"][
            "wer_percent"
        ]
        for c in conditions
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6)
    )

    fig.suptitle(
        "Azure clinical role identification: "
        "method and cluster-policy sensitivity"
    )

    for ax, values, title, ylabel, limit in [
        (
            axes[0],
            agreement,
            "Temporal role agreement",
            "Agreement (%) - higher is better",
            115
        ),
        (
            axes[1],
            wer,
            "Role-constrained WER",
            "Error rate (%) - lower is better",
            max(wer) * 1.22
        )
    ]:

        bars = ax.bar(
            labels,
            values,
            color=colors,
            width=0.58
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in values],
            padding=5
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, limit)

        ax.tick_params(
            axis="x",
            labelsize=10
        )

        ax.grid(axis="y", alpha=0.2)

    axes[0].set_yticks(
        np.arange(0, 101, 20)
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.97,
        top=0.80,
        bottom=0.23,
        wspace=0.30
    )

    fig.text(
        0.5, 0.035,
        "Three development consultations; "
        "4,130 reference-evaluable Azure entries.\n"
        "Hybrid retains the two largest native clusters and "
        "marks additional-cluster words as unknown.\n"
        "Strict condition abstains when the detected speaker "
        "count is not two. Cluster policy is post hoc.",
        ha="center",
        va="bottom",
        fontsize=10
    )

    save(fig, "M03_azure_cluster_policy_sensitivity")


def plot_error_components(pooled):

    conditions = [
        "cohere_hybrid",
        "azure_hybrid"
    ]

    labels = [COHERE, AZURE]

    fig, ax = plt.subplots(figsize=(12, 5))

    totals = np.zeros(2)

    for key, label, color in [
        ("substitutions", "Substitutions", BLUE),
        ("deletions", "Deletions", GOLD),
        ("insertions", "Insertions", RED)
    ]:

        values = np.array([
            pooled[c]["role_constrained_wer"][
                "counts"
            ][key]
            for c in conditions
        ])

        bars = ax.barh(
            labels,
            values,
            left=totals,
            height=0.48,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:,}" for v in values
            ],
            label_type="center",
            color="white",
            fontsize=11
        )

        totals += values

    for index, total in enumerate(totals):

        ax.text(
            total + 12,
            index,
            f"{int(total):,} errors",
            va="center"
        )

    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) * 1.23)

    ax.set_title(
        "Role-constrained word error components"
    )

    ax.set_xlabel(
        "Number of normalized word errors - lower is better"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.subplots_adjust(
        left=0.28,
        right=0.97,
        top=0.86,
        bottom=0.28
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.15),
        ncol=3,
        frameon=False
    )

    fig.text(
        0.5, 0.035,
        "Three development consultations; identical pooled "
        "reference denominator of 4,647 words.\n"
        "Insertion totals include normalized words assigned "
        "an unknown clinical role.",
        ha="center",
        va="bottom",
        fontsize=10
    )

    save(fig, "M04_pipeline_word_error_components")


def main():

    assert not OUTPUT.exists(), (
        "Existing charts detected. Do not overwrite."
    )

    verified = verify_evidence()

    summary = read_json(
        ROOT / "evaluation_summary_v1.json"
    )

    assert summary["baseline_reproduction"] == "PASS"
    assert summary["consultations"] == 3
    assert summary["reserved_cases_used"] is False
    assert summary["predictions_modified"] is False
    assert summary["new_model_inference"] is False
    assert summary["new_api_requests"] == 0
    assert summary["azure_adapter_policy_post_hoc"] is True

    pooled = summary["pooled"]

    for result in pooled.values():

        assert result["role_constrained_wer"][
            "counts"
        ]["reference_words"] == 4647

    assert pooled["cohere_hybrid"][
        "role_constrained_wer"
    ]["counts"]["word_errors"] == 751

    assert pooled["azure_hybrid"][
        "role_constrained_wer"
    ]["counts"]["word_errors"] == 531

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    plot_quality(pooled)
    plot_wer(summary)
    plot_azure_sensitivity(pooled)
    plot_error_components(pooled)

    assert len(list(OUTPUT.glob("*.png"))) == 4
    assert len(list(OUTPUT.glob("*.pdf"))) == 4

    assert verify_evidence() == verified

    print("\nCharts generated: 4")
    print("PNG files: 4")
    print("PDF files: 4")
    print("Reserved cases used: False")
    print("New model inference: False")
    print("API requests submitted: 0")

    print("\nMIXED PIPELINE COMPARISON PLOTS: PASS")


if __name__ == "__main__":

    main()
