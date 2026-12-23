"""Generate consolidated V5 development benchmark figures."""

import csv
import json
import hashlib

from pathlib import Path
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(
    "results/evaluation/asr_open_model_comparison_v5"
)

OUT = ROOT / "charts"

PRIMARY_MODELS = [
    "B0_Whisper_small_en",
    "O1_Whisper_large_v3",
    "O2_Parakeet",
    "O3_Qwen3_ASR_1_7B",
    "O18_Cohere_Transcribe_2",
    "O19_Cohere_Nano",
    "MedASR",
    "TranscribePsy2_0_6B",
    "Granite_TurboCTC_470M"
]

FULL_MODELS = PRIMARY_MODELS + [
    "Canary_Qwen_2_5B"
]

LABELS = dict(zip(
    FULL_MODELS,
    [
        "Whisper small.en",
        "Whisper large-v3",
        "Parakeet TDT 0.6B v2",
        "Qwen3-ASR 1.7B",
        "Cohere Transcribe 2.0",
        "Cohere Nano",
        "MedASR",
        "TranscribePsy2 0.6B",
        "Granite TurboCTC 470M",
        "Canary-Qwen 2.5B"
    ]
))

SOURCES = {}
FIGURES = []

SCOPE = (
    "PriMock57: 12 development consultations. "
    "Reserved evaluation cases excluded."
)

RUNTIME_NOTE = (
    "Descriptive comparison of tested configurations; "
    "hardware and measurement boundaries differ."
)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, models=None, keys=None, expected=None):

    path = ROOT / name

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    if models is not None:

        assert {r["model"] for r in rows} == set(models), name

    if expected is not None:

        assert len(rows) == expected, name

    if keys is not None:

        assert len({
            tuple(r[key] for key in keys)
            for r in rows
        }) == len(rows), name

    SOURCES[name] = sha(path)

    return rows


def ordered(rows, models):

    lookup = {
        row["model"]: row
        for row in rows
    }

    return [lookup[model] for model in models]


def numbers(rows, key):

    values = np.asarray([
        float(row[key])
        for row in rows
    ])

    assert np.isfinite(values).all(), key

    return values


def finish(fig, name, note=SCOPE):

    fig.text(
        0.5, 0.025,
        note,
        ha="center",
        fontsize=9,
        wrap=True
    )

    fig.tight_layout(
        rect=(0, 0.07, 1, 1)
    )

    FIGURES.append((name, fig))


def horizontal_base(models, title, xlabel):

    fig, ax = plt.subplots(
        figsize=(11, 6.5)
    )

    y = np.arange(len(models))

    ax.set_yticks(
        y,
        [LABELS[m] for m in models]
    )

    ax.set_ylim(len(models) - 0.5, -0.5)

    ax.set_title(title, pad=15)
    ax.set_xlabel(xlabel)

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    return fig, ax, y


def metric_chart(
    name,
    title,
    rows,
    metric,
    xlabel,
    note=SCOPE
):

    rows = sorted(
        rows,
        key=lambda r: float(r[metric])
    )

    models = [r["model"] for r in rows]

    values = numbers(rows, metric)

    fig, ax, y = horizontal_base(
        models, title, xlabel
    )

    colors = [
        "#64748b"
        if m == PRIMARY_MODELS[0]
        else "#24866e"
        if m == "O18_Cohere_Transcribe_2"
        else "#4c78a8"
        for m in models
    ]

    bars = ax.barh(
        y, values,
        color=colors,
        height=0.62
    )

    ax.bar_label(
        bars,
        fmt=(
            "%.5f" if metric == "pooled_rtf"
            else "%.0f" if metric == "items_longer_than_2s"
            else "%.2f"
        ),
        padding=4
    )

    ax.set_xlim(
        0,
        max(values) * 1.18 or 1
    )

    finish(fig, name, note)


def speaker_chart(name, title, rows, models):

    fig, ax, y = horizontal_base(
        models, title, "WER (%)"
    )

    width = 0.34

    lookup = {
        (r["model"], r["speaker"]): r
        for r in rows
    }

    largest = 0

    for role, offset, color in [
        ("doctor", -width / 2, "#4c78a8"),
        ("patient", width / 2, "#e29c45")
    ]:

        values = numbers(
            [lookup[(m, role)] for m in models],
            "wer_pct"
        )

        largest = max(largest, max(values))

        bars = ax.barh(
            y + offset,
            values,
            height=width,
            label=role.title(),
            color=color
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

    ax.set_xlim(0, largest * 1.25)
    ax.legend()

    finish(fig, name)


def error_chart(name, title, rows, models):

    rows = ordered(rows, models)

    fig, ax, y = horizontal_base(
        models, title, "Word edit count"
    )

    left = np.zeros(len(models))

    for field, color in [
        ("substitutions", "#4c78a8"),
        ("deletions", "#e29c45"),
        ("insertions", "#c65f5f")
    ]:

        values = numbers(rows, field)

        ax.barh(
            y,
            values,
            left=left,
            label=field.title(),
            color=color
        )

        left += values

    ax.legend()
    ax.set_xlim(0, max(left) * 1.2)

    finish(fig, name)


def consultation_chart(
    name,
    title,
    rows,
    models
):

    cases = sorted({
        row["case_id"]
        for row in rows
    })

    assert len(cases) == 12

    lookup = {
        (r["model"], r["case_id"]): r
        for r in rows
    }

    assert len(lookup) == len(models) * 12

    matrix = np.array([
        [
            float(lookup[(model, case)]["wer_pct"])
            for case in cases
        ]
        for model in models
    ])

    fig, ax = plt.subplots(
        figsize=(15, 7.5)
    )

    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap="YlOrRd"
    )

    ax.set_yticks(
        range(len(models)),
        [LABELS[m] for m in models]
    )

    ax.set_xticks(
        range(len(cases)),
        [
            c.replace("day", "D")
             .replace("_consultation", "-C")
            for c in cases
        ],
        rotation=40,
        ha="right"
    )

    ax.set_title(title)

    for i in range(len(models)):

        for j in range(len(cases)):

            value = matrix[i, j]

            ax.text(
                j, i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if im.norm(value) > 0.65
                    else "black"
                )
            )

    fig.colorbar(
        im,
        ax=ax,
        label="WER (%)"
    )

    finish(fig, name)


def forest_chart(
    name,
    policy,
    stats,
    models
):

    candidates = models[1:]

    lookup = {
        (r["policy"], r["model_a"], r["model_b"]): r
        for r in stats
    }

    rows = [
        lookup[(policy, models[0], candidate)]
        for candidate in candidates
    ]

    values = numbers(
        rows, "pooled_wer_improvement_pp"
    )

    lower = numbers(
        rows, "bootstrap_ci_lower_pp"
    )

    upper = numbers(
        rows, "bootstrap_ci_upper_pp"
    )

    assert np.all(lower <= upper)

    fig, ax, y = horizontal_base(
        candidates,
        policy.title() + " WER: paired bootstrap",
        "WER improvement vs baseline (percentage points)"
    )

    for i in range(len(candidates)):

        color = (
            "#24866e" if lower[i] > 0
            else "#c65f5f" if upper[i] < 0
            else "#64748b"
        )

        ax.hlines(
            y[i],
            lower[i],
            upper[i],
            color=color,
            linewidth=2
        )

        ax.scatter(
            values[i], y[i],
            color=color,
            zorder=3
        )

    ax.axvline(
        0,
        linestyle="--",
        color="black",
        alpha=0.5
    )

    finish(
        fig,
        name,
        "12 paired consultations; 95% exploratory, "
        "unadjusted bootstrap intervals. "
        "Positive improvement favors candidate."
    )


def pairwise_chart(name, policy, stats, models):

    n = len(models)

    matrix = np.zeros((n, n))

    for row in stats:

        if row["policy"] != policy:
            continue

        i = models.index(row["model_a"])
        j = models.index(row["model_b"])

        value = float(
            row["pooled_wer_improvement_pp"]
        )

        matrix[i, j] = value
        matrix[j, i] = -value

    limit = np.abs(matrix).max()

    fig, ax = plt.subplots(
        figsize=(12, 9.5)
    )

    im = ax.imshow(
        matrix,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit
    )

    names = [LABELS[m] for m in models]

    ax.set_xticks(
        range(n),
        names,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(n),
        names
    )

    ax.set_xlabel("Candidate B")
    ax.set_ylabel("Comparator A")

    ax.set_title(
        policy.title() +
        " pairwise pooled WER improvement"
    )

    for i in range(n):

        for j in range(n):

            value = matrix[i, j]

            ax.text(
                j, i,
                "-" if i == j else f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    "white"
                    if abs(value) > limit * 0.65
                    else "black"
                )
            )

    fig.colorbar(
        im,
        ax=ax,
        label="WER A minus WER B (pp)"
    )

    finish(fig, name)


def main():

    assert ROOT.is_dir()

    assert not OUT.exists(), (
        "Chart directory already exists. "
        "Preserve or archive it before rerunning."
    )

    primary = load(
        "model_summary.csv",
        PRIMARY_MODELS,
        ("model",),
        9
    )

    full = load(
        "full_transcript_model_summary.csv",
        FULL_MODELS,
        ("model",),
        10
    )

    primary_roles = load(
        "speaker_role_summary.csv",
        PRIMARY_MODELS,
        ("model", "speaker"),
        18
    )

    full_roles = load(
        "full_transcript_speaker_summary.csv",
        FULL_MODELS,
        ("model", "speaker"),
        20
    )

    primary_cases = load(
        "per_consultation_comparison.csv",
        PRIMARY_MODELS,
        ("model", "case_id"),
        108
    )

    full_cases = load(
        "full_transcript_per_consultation.csv",
        FULL_MODELS,
        ("model", "case_id"),
        120
    )

    runtime = load(
        "runtime_comparison.csv",
        FULL_MODELS,
        ("model",),
        10
    )

    timestamps = load(
        "timestamp_quality_summary.csv",
        PRIMARY_MODELS,
        ("model",),
        9
    )

    applicability = load(
        "timestamp_applicability.csv",
        FULL_MODELS,
        ("model",),
        10
    )

    unavailable = [
        row["model"]
        for row in applicability
        if row["word_timestamps_available"].lower()
        == "false"
    ]

    assert unavailable == ["Canary_Qwen_2_5B"]

    stats = load(
        "statistical_comparison.csv",
        keys=("policy", "model_a", "model_b"),
        expected=81
    )

    expected_pairs = {
        (policy, a, b)
        for policy, models in [
            ("primary", PRIMARY_MODELS),
            ("full", FULL_MODELS)
        ]
        for a, b in combinations(models, 2)
    }

    assert {
        (r["policy"], r["model_a"], r["model_b"])
        for r in stats
    } == expected_pairs

    # F01-F04: overall accuracy

    metric_chart(
        "F01_primary_wer",
        "Primary word error rate",
        primary,
        "wer_pct",
        "WER (%)"
    )

    metric_chart(
        "F02_primary_cer",
        "Primary character error rate",
        primary,
        "cer_pct",
        "CER (%)"
    )

    metric_chart(
        "F03_full_wer",
        "Full-transcript word error rate",
        full,
        "wer_pct",
        "WER (%)"
    )

    metric_chart(
        "F04_full_cer",
        "Full-transcript character error rate",
        full,
        "cer_pct",
        "CER (%)"
    )

    # F05-F06: speaker-specific accuracy

    speaker_chart(
        "F05_primary_speaker_wer",
        "Primary WER by speaker role",
        primary_roles,
        PRIMARY_MODELS
    )

    speaker_chart(
        "F06_full_speaker_wer",
        "Full-transcript WER by speaker role",
        full_roles,
        FULL_MODELS
    )

    # F07-F08: error composition

    error_chart(
        "F07_primary_error_composition",
        "Primary word error composition",
        primary,
        PRIMARY_MODELS
    )

    error_chart(
        "F08_full_error_composition",
        "Full-transcript word error composition",
        full,
        FULL_MODELS
    )

    # F09-F10: consultation-level performance

    consultation_chart(
        "F09_primary_consultation_heatmap",
        "Primary WER by consultation (%)",
        primary_cases,
        PRIMARY_MODELS
    )

    consultation_chart(
        "F10_full_consultation_heatmap",
        "Full-transcript WER by consultation (%)",
        full_cases,
        FULL_MODELS
    )

    # F11-F12: paired statistical uncertainty

    forest_chart(
        "F11_primary_bootstrap",
        "primary",
        stats,
        PRIMARY_MODELS
    )

    forest_chart(
        "F12_full_bootstrap",
        "full",
        stats,
        FULL_MODELS
    )

    # F13-F14: computational efficiency

    metric_chart(
        "F13_runtime_minutes",
        "Recorded processing runtime",
        runtime,
        "total_runtime_minutes",
        "Minutes",
        RUNTIME_NOTE
    )

    metric_chart(
        "F14_real_time_factor",
        "Recorded real-time factor",
        runtime,
        "pooled_rtf",
        "Runtime / original audio duration",
        RUNTIME_NOTE
    )

    # F15: GPU memory, preserving missing values

    rr = ordered(runtime, FULL_MODELS)

    fig, ax, y = horizontal_base(
        FULL_MODELS,
        "Maximum recorded GPU memory",
        "GiB"
    )

    memory_values = [
        float(r["maximum_recorded_gpu_memory_gib"])
        for r in rr
        if r["maximum_recorded_gpu_memory_gib"] != ""
    ]

    limit = max(memory_values + [1])

    for i, row in enumerate(rr):

        value = row["maximum_recorded_gpu_memory_gib"]

        if value == "":

            label = (
                "N/A - CPU"
                if "cpu" in row["device"].lower()
                else "Not recorded"
            )

            ax.text(
                0.1, y[i], label,
                va="center",
                fontsize=9
            )

        else:

            bars = ax.barh(
                y[i], float(value),
                color="#4c78a8"
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                padding=4
            )

    ax.set_xlim(0, limit * 1.25)

    finish(
        fig,
        "F15_gpu_memory",
        "Missing values are not zero. "
        "Memory instrumentation differs between frameworks."
    )

    # F16-F17: structural timestamp diagnostics

    metric_chart(
        "F16_zero_duration_timestamps",
        "Zero-duration word timestamp items",
        timestamps,
        "zero_duration_pct",
        "Share of timestamp items (%)",
        "Nine timestamp-capable configurations. "
        "Structural diagnostic, not measured alignment accuracy."
    )

    metric_chart(
        "F17_long_word_timestamps",
        "Word timestamp items longer than two seconds",
        timestamps,
        "items_longer_than_2s",
        "Number of items",
        "Long-duration items are review flags, "
        "not necessarily transcription errors."
    )

    # F18-F19: model-to-model comparisons

    pairwise_chart(
        "F18_primary_pairwise_heatmap",
        "primary",
        stats,
        PRIMARY_MODELS
    )

    pairwise_chart(
        "F19_full_pairwise_heatmap",
        "full",
        stats,
        FULL_MODELS
    )

    assert len(FIGURES) == 19

    OUT.mkdir(exist_ok=False)

    image_hashes = {}

    for name, fig in FIGURES:

        for extension in ("png", "svg"):

            path = OUT / f"{name}.{extension}"

            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight"
            )

            assert path.stat().st_size > 0

            image_hashes[path.name] = sha(path)

        plt.close(fig)

        print("PASS:", name)

    assert len(image_hashes) == 38

    manifest = {
        "scope": "12 development consultations",
        "reserved_evaluation_cases_used": False,
        "primary_models": PRIMARY_MODELS,
        "full_models": FULL_MODELS,
        "runtime_models": FULL_MODELS,
        "timestamp_models": PRIMARY_MODELS,
        "vibevoice_feasibility_only": True,
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "figure_count": 19,
        "image_file_count": 38,
        "input_sha256": SOURCES,
        "output_sha256": image_hashes
    }

    with (OUT / "chart_manifest.json").open(
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(manifest, f, indent=2)

    print(
        "\nCHART GENERATION: PASS "
        "(19 figures, 38 image files)"
    )


if __name__ == "__main__":
    main()