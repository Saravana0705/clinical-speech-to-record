import argparse
import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path("results/evaluation")

RULE = ROOT / "cohere_pyannote_role_attribution_dev_v1"

WER = ROOT / "cohere_pyannote_role_constrained_wer_dev_v1"

LLM = ROOT / "cohere_pyannote_llm_role_attribution_dev_v1"

HYBRID = ROOT / "cohere_pyannote_hybrid_role_attribution_dev_v1"

OUTPUT = HYBRID / "charts"

COLORS = [
    "#3D7893",
    "#D49B37",
    "#40866B"
]


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def verified_summary(root, name):

    manifest = read_json(
        root / "evidence_sha256.json"
    )

    for filename, expected in manifest.items():

        assert sha256(root / filename) == expected

    print(root.name, "| Evidence integrity: PASS")

    return read_json(root / name)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    rule = verified_summary(
        RULE,
        "evaluation_summary_v1.json"
    )

    wer = verified_summary(
        WER,
        "role_constrained_wer_summary_v1.json"
    )

    llm = verified_summary(
        LLM,
        "evaluation_summary_v1.json"
    )

    hybrid = verified_summary(
        HYBRID,
        "evaluation_summary_v1.json"
    )

    assert hybrid[
        "all_hybrid_predictions_equal_llm"
    ] is True

    assert hybrid["reserved_cases_used"] is False
    assert hybrid["new_model_inference"] is False

    assert hybrid[
        "actual_hybrid_end_to_end_latency_measured"
    ] is False

    assert hybrid["consultations"] == 3

    assert hybrid["pooled"] == llm["pooled"]

    assert sha256(
        LLM / "evaluation_summary_v1.json"
    ) == hybrid["llm_evaluation_summary_sha256"]

    assert sha256(
        RULE / "evaluation_summary_v1.json"
    ) == llm["rule_baseline_summary_sha256"]

    assert sha256(
        WER / "role_constrained_wer_summary_v1.json"
    ) == llm["wer_baseline_summary_sha256"]

    freeze_path = Path(
        "results/asr/"
        "cohere_pyannote_hybrid_role_attribution_dev_v1/"
        "prediction_freeze_v1.json"
    )

    assert sha256(freeze_path) == (
        hybrid["hybrid_prediction_freeze_sha256"]
    )

    agreement = [
        item["pooled"]["exclusive"][
            "temporal_role_agreement"
        ]["overall_agreement_percent"]
        for item in [rule, llm, hybrid]
    ]

    rule_wer = [
        row["role_constrained_wer_percent"]
        for row in wer["pooled"]
        if row["mode"] == "exclusive"
        and row["condition"] == "automatic"
    ]

    assert len(rule_wer) == 1

    role_wer = [
        rule_wer[0],
        llm["pooled"]["exclusive"][
            "role_constrained_wer_percent"
        ],
        hybrid["pooled"]["exclusive"][
            "role_constrained_wer_percent"
        ]
    ]

    runtime = [
        0.0,
        hybrid["historical_llm_only_runtime_seconds"],
        hybrid["estimated_hybrid_llm_runtime_seconds"]
    ]

    assert [
        round(value, 2)
        for value in agreement
    ] == [84.64, 98.73, 98.73]

    assert [
        round(value, 2)
        for value in role_wer
    ] == [40.63, 16.16, 16.16]

    print("Temporal agreement values:", agreement)
    print("Role-constrained WER values:", role_wer)
    print("LLM processing seconds:", runtime)

    assert not OUTPUT.exists(), (
        "Chart directory already exists. Do not overwrite."
    )

    if not args.execute:

        print("\nHYBRID PLOT DRY RUN: PASS")
        return

    OUTPUT.mkdir(parents=True, exist_ok=False)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "savefig.dpi": 300
    })

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6)
    )

    labels = [
        "Rule-based",
        "LLM-only",
        "Hybrid"
    ]

    panels = [
        (
            agreement,
            "Temporal role agreement",
            "Agreement (%) - higher is better",
            115,
            "%"
        ),
        (
            role_wer,
            "Role-constrained WER",
            "Error rate (%) - lower is better",
            50,
            "%"
        ),
        (
            runtime,
            "LLM processing time",
            "Processing time (seconds)",
            800,
            " s"
        )
    ]

    for index, (ax, panel) in enumerate(
        zip(axes, panels)
    ):

        values, title, ylabel, maximum, unit = panel

        bars = ax.bar(
            labels,
            values,
            color=COLORS,
            width=0.62,
            edgecolor=COLORS
        )

        value_labels = [
            f"{value:.2f}{unit}"
            for value in values
        ]

        if index == 2:

            bars[2].set_hatch("///")
            bars[2].set_edgecolor("#254F40")

            value_labels = [
                "0 s",
                f"{values[1]:.2f} s",
                f"{values[2]:.2f} s*"
            ]

        ax.bar_label(
            bars,
            labels=value_labels,
            padding=4,
            fontsize=10
        )

        ax.set_title(title, pad=12)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, maximum)

        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Clinical speaker-role identification: "
        "quality and LLM processing trade-off",
        fontsize=17,
        y=0.95
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        top=0.80,
        bottom=0.27,
        wspace=0.40
    )

    fig.text(
        0.5,
        0.055,
        (
            "Three development consultations; exclusive diarization; "
            "4,095 reference-evaluable ASR word entries.\n"
            "Hybrid predictions exactly match the LLM-only predictions "
            "in this retrospective development replay.\n"
            "*Hybrid LLM time estimated from one historical fallback inference. "
            "Rule-based processing and other pipeline stages are excluded.\n"
            "Actual end-to-end hybrid latency and independent "
            "generalization have not been evaluated."
        ),
        ha="center",
        va="bottom",
        fontsize=9
    )

    for extension in ["png", "pdf"]:

        path = OUTPUT / (
            "H01_hybrid_role_quality_runtime_comparison."
            + extension
        )

        assert not path.exists()

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Created:", path.name)

    plt.close(fig)

    print("\nCharts generated: 1")
    print("PNG files: 1")
    print("PDF files: 1")
    print("New model inference: False")
    print("Reserved cases used: False")

    print("\nHYBRID ROLE COMPARISON PLOT: PASS")


if __name__ == "__main__":

    main()
