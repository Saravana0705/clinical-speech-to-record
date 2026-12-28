"""Compare historical mixed-audio processing component times."""

import hashlib
import json
import math

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ASR = Path("results/asr")
EVAL = Path("results/evaluation")

OUTPUT = EVAL / "mixed_pipeline_runtime_comparison_dev_v1"

CASES = [
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
]

COHERE = ASR / (
    "cohere_mixed_development_v1/"
    "development_summary_v1.json"
)

AZURE = ASR / (
    "azure_mai25_mixed_development_v1/"
    "development_summary_v1.json"
)

COHERE_HYBRID = EVAL / (
    "cohere_pyannote_hybrid_role_attribution_dev_v1/"
    "evaluation_summary_v1.json"
)

AZURE_HYBRID = ASR / (
    "azure_mai25_hybrid_role_attribution_dev_v1/"
    "hybrid_role_summary_v1.json"
)

PYANNOTE = ASR / (
    "speaker_attribution_mixed_dev_v1/"
    "pyannote_full_v1"
)

QUALITY = EVAL / (
    "mixed_pipeline_role_comparison_dev_v1/"
    "evaluation_summary_v1.json"
)

BLUE = "#417D9D"
GOLD = "#D49B37"
GREEN = "#3D856C"
PURPLE = "#8B7DB1"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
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


def write_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(data, file, indent=2)


def close(a, b):

    assert math.isclose(
        a, b, rel_tol=1e-8, abs_tol=1e-6
    ), (a, b)


def index_cases(summary):

    rows = summary["recording_results"]

    result = {
        row["case_id"]: row
        for row in rows
    }

    assert len(rows) == 3
    assert set(result) == set(CASES)

    return result


def collect():

    paths = [
        COHERE,
        AZURE,
        COHERE_HYBRID,
        AZURE_HYBRID,
        QUALITY
    ] + [
        PYANNOTE / f"{case}.json"
        for case in CASES
    ]

    hashes = {
        path.as_posix(): sha256(path)
        for path in paths
    }

    c = read_json(COHERE)
    a = read_json(AZURE)
    ch = read_json(COHERE_HYBRID)
    ah = read_json(AZURE_HYBRID)
    quality = read_json(QUALITY)

    assert quality["reserved_cases_used"] is False
    assert quality["predictions_modified"] is False

    assert ch[
        "actual_hybrid_end_to_end_latency_measured"
    ] is False

    assert ch["reserved_cases_used"] is False
    assert ah["reserved_cases_used"] is False

    assert a["api_requests"] == 3
    assert ah["local_llm_requests"] == 1
    assert ah["external_api_requests"] == 0

    ci = index_cases(c)
    ai = index_cases(a)
    chi = index_cases(ch)
    ahi = index_cases(ah)

    rows = []

    for case in CASES:

        p = read_json(
            PYANNOTE / f"{case}.json"
        )

        duration = ci[case]["audio_seconds"]

        close(
            duration,
            ai[case]["audio_duration_seconds"]
        )

        close(
            duration,
            p["duration_seconds"]
        )

        row = {
            "case_id": case,
            "audio_seconds": duration,
            "cohere_asr_seconds":
                ci[case]["runtime_seconds"],
            "pyannote_diarization_seconds":
                p["inference_seconds"],
            "cohere_estimated_fallback_seconds":
                chi[case][
                    "estimated_fallback_llm_runtime_seconds"
                ],
            "azure_integrated_api_seconds":
                ai[case]["runtime_seconds"],
            "azure_measured_fallback_seconds":
                ahi[case]["llm_runtime_seconds"]
        }

        row["cohere_component_sum_seconds"] = (
            row["cohere_asr_seconds"]
            + row["pyannote_diarization_seconds"]
            + row["cohere_estimated_fallback_seconds"]
        )

        row["azure_component_sum_seconds"] = (
            row["azure_integrated_api_seconds"]
            + row["azure_measured_fallback_seconds"]
        )

        rows.append(row)

    keys = [
        key for key in rows[0]
        if key != "case_id"
    ]

    pooled = {
        key: sum(row[key] for row in rows)
        for key in keys
    }

    close(pooled["audio_seconds"], 1544.28)

    close(
        pooled["cohere_asr_seconds"],
        c["runtime_seconds"]
    )

    close(
        pooled["azure_integrated_api_seconds"],
        a["total_runtime_seconds"]
    )

    close(
        pooled["cohere_estimated_fallback_seconds"],
        ch["estimated_hybrid_llm_runtime_seconds"]
    )

    close(
        pooled["azure_measured_fallback_seconds"],
        ah["total_llm_runtime_seconds"]
    )

    pooled["cohere_component_sum_rtf"] = (
        pooled["cohere_component_sum_seconds"]
        / pooled["audio_seconds"]
    )

    pooled["azure_component_sum_rtf"] = (
        pooled["azure_component_sum_seconds"]
        / pooled["audio_seconds"]
    )

    pooled["component_time_ratio_cohere_to_azure"] = (
        pooled["cohere_component_sum_seconds"]
        / pooled["azure_component_sum_seconds"]
    )

    pooled["pyannote_share_percent"] = (
        100
        * pooled["pyannote_diarization_seconds"]
        / pooled["cohere_component_sum_seconds"]
    )

    for path in paths:

        assert sha256(path) == hashes[path.as_posix()]

    return {
        "experiment_id":
            "mixed_pipeline_runtime_comparison_dev_v1",
        "consultations": 3,
        "runtime_method":
            "historical_component_sum",
        "controlled_same_hardware_benchmark": False,
        "end_to_end_latency_measured": False,
        "cohere_hybrid_fallback_estimated": True,
        "source_sha256_at_collection": hashes,
        "excluded_components": [
            "rule-based role processing",
            "speaker-word alignment",
            "file preparation and transfer",
            "separately timed model setup",
            "other pipeline overhead"
        ],
        "environments": {
            "cohere_asr": "Kaggle Tesla T4 GPU",
            "pyannote": "Local laptop CPU",
            "azure_asr_diarization":
                "Azure Speech managed API",
            "llm_fallback": "Local laptop CPU"
        },
        "new_model_inference": False,
        "new_api_requests": 0,
        "reserved_cases_used": False,
        "pooled": pooled,
        "recording_results": rows
    }


def save(fig, directory, name):

    for extension in ["png", "pdf"]:

        path = directory / f"{name}.{extension}"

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


def plot_components(summary, directory):

    p = summary["pooled"]

    fig, ax = plt.subplots(figsize=(13, 6))

    c_asr = p["cohere_asr_seconds"] / 60
    c_diar = p["pyannote_diarization_seconds"] / 60
    c_llm = p["cohere_estimated_fallback_seconds"] / 60

    a_api = p["azure_integrated_api_seconds"] / 60
    a_llm = p["azure_measured_fallback_seconds"] / 60

    ax.barh(
        0, c_asr, height=0.45,
        color=BLUE, label="Cohere ASR"
    )

    ax.barh(
        0, c_diar, height=0.45,
        left=c_asr,
        color=GOLD, label="Pyannote CPU diarization"
    )

    ax.barh(
        0, c_llm, height=0.45,
        left=c_asr + c_diar,
        color=GREEN,
        edgecolor="#285B46",
        hatch="//",
        label="Estimated Cohere fallback"
    )

    ax.barh(
        1, a_api, height=0.45,
        color=PURPLE,
        label="Azure integrated API"
    )

    ax.barh(
        1, a_llm, height=0.45,
        left=a_api,
        color=GREEN,
        label="Measured Azure fallback"
    )

    c_total = c_asr + c_diar + c_llm
    a_total = a_api + a_llm

    ax.text(
        c_total + 0.5, 0,
        f"{c_total:.2f} min*",
        va="center"
    )

    ax.text(
        a_total + 0.5, 1,
        f"{a_total:.2f} min",
        va="center"
    )

    ax.set_yticks(
        [0, 1],
        [
            "Cohere + Pyannote + Hybrid",
            "Azure MAI 2.5 + Hybrid"
        ]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, c_total * 1.20)
    ax.grid(axis="x", alpha=0.2)

    ax.set_title(
        "Historical pipeline processing-component times"
    )

    ax.set_xlabel(
        "Component-time sum (minutes)"
    )

    fig.subplots_adjust(
        left=0.28,
        right=0.96,
        top=0.87,
        bottom=0.34
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.205),
        ncol=2,
        frameon=False,
        fontsize=10
    )

    fig.text(
        0.5, 0.035,
        "Three development consultations; "
        "1,544.28 seconds of audio.\n"
        "*Cohere includes a historical fallback estimate. "
        "Other pipeline overhead is excluded.\n"
        "Different execution environments; "
        "not a controlled end-to-end latency benchmark.",
        ha="center",
        va="bottom",
        fontsize=10
    )

    save(
        fig, directory,
        "R01_pipeline_processing_components"
    )


def plot_per_case(summary, directory):

    rows = summary["recording_results"]

    labels = [
        row["case_id"]
        for row in rows
    ]

    c = [
        row["cohere_component_sum_seconds"]
        for row in rows
    ]

    a = [
        row["azure_component_sum_seconds"]
        for row in rows
    ]

    y = np.arange(len(labels))
    height = 0.30

    fig, ax = plt.subplots(figsize=(12, 6))

    cb = ax.barh(
        y - height / 2,
        c,
        height=height,
        color=BLUE,
        label="Cohere + Pyannote + Hybrid"
    )

    cb[2].set_hatch("//")
    cb[2].set_edgecolor("#28526C")

    ab = ax.barh(
        y + height / 2,
        a,
        height=height,
        color=GOLD,
        label="Azure MAI 2.5 + Hybrid"
    )

    ax.bar_label(
        cb,
        labels=[
            f"{v:,.2f} s" + ("*" if i == 2 else "")
            for i, v in enumerate(c)
        ],
        padding=4
    )

    ax.bar_label(
        ab,
        labels=[f"{v:,.2f} s" for v in a],
        padding=4
    )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()

    ax.set_xlim(
        0, max(c + a) * 1.23
    )

    ax.grid(axis="x", alpha=0.2)

    ax.set_title(
        "Historical processing-component times by consultation"
    )

    ax.set_xlabel(
        "Component-time sum (seconds)"
    )

    fig.subplots_adjust(
        left=0.27,
        right=0.96,
        top=0.88,
        bottom=0.29
    )

    fig.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.16),
        ncol=2,
        frameon=False
    )

    fig.text(
        0.5, 0.035,
        "*Day 3 Cohere includes an estimated LLM fallback "
        "time from historical inference.\n"
        "Different computing environments; "
        "other pipeline overhead is excluded.\n"
        "Values are component-time sums, "
        "not measured end-to-end latency.",
        ha="center",
        va="bottom",
        fontsize=10
    )

    save(
        fig, directory,
        "R02_pipeline_processing_time_by_consultation"
    )


def main():

    assert not OUTPUT.exists(), (
        "Existing experiment detected. Do not overwrite."
    )

    summary = collect()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    charts = OUTPUT / "charts"

    charts.mkdir()

    path = OUTPUT / "runtime_summary_v1.json"

    write_json(path, summary)

    plot_components(summary, charts)
    plot_per_case(summary, charts)

    for name, expected in summary[
        "source_sha256_at_collection"
    ].items():

        assert sha256(Path(name)) == expected

    evidence = {
        item.relative_to(OUTPUT).as_posix(): sha256(item)
        for item in sorted(OUTPUT.rglob("*"))
        if item.is_file()
    }

    assert len(evidence) == 5

    write_json(
        OUTPUT / "evidence_sha256.json",
        evidence
    )

    print("\nPOOLED RUNTIME RESULTS:")

    print(json.dumps(
        summary["pooled"],
        indent=2
    ))

    print("\nConsultations: 3")
    print("Source evidence modified: False")
    print("New API requests: 0")
    print("New model inference: False")
    print("Actual end-to-end latency measured: False")

    print("\nMIXED PIPELINE RUNTIME COMPARISON: PASS")


if __name__ == "__main__":

    main()
