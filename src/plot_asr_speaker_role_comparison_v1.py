"""Compare transcription accuracy by known speaker role."""

import csv
import json
import hashlib

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(
    "results/evaluation/asr_speaker_role_lexical_v1"
)

OUTPUT = ROOT / "charts"

LABELS = {
    "B0_Whisper_small_en": "Whisper small.en",
    "O1_Whisper_large_v3": "Whisper large-v3",
    "O2_Parakeet": "Parakeet TDT v2",
    "O3_Qwen3_ASR_1_7B": "Qwen3-ASR 1.7B",
    "O18_Cohere_Transcribe_2": "Cohere Transcribe 2.0",
    "O19_Cohere_Nano": "Cohere Nano",
    "MedASR": "MedASR",
    "TranscribePsy2_0_6B": "TranscribePsy2 0.6B",
    "Granite_TurboCTC_470M": "Granite TurboCTC",
    "Canary_Qwen_2_5B": "Canary-Qwen 2.5B",
    "Deepgram_Nova3_Medical": "Deepgram Nova-3 Medical",
    "Azure_MAI_Transcribe_2_5": "Azure MAI-Transcribe-2.5",
    "Speechmatics_Oak_1": "Speechmatics Oak 1"
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    assert not OUTPUT.exists()

    evidence = json.loads(
        (ROOT / "verification_v1.json")
        .read_text(encoding="utf-8-sig")
    )

    assert evidence["status"] == "PASS"

    for filename, digest in evidence["output_sha256"].items():
        assert sha256(ROOT / filename) == digest

    with (ROOT / "speaker_role_summary_v1.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    assert len(rows) == 26

    scores = {
        (r["model"], r["speaker_role"]): r
        for r in rows
    }

    assert len(scores) == 26

    models = sorted(
        LABELS,
        key=lambda m: float(
            scores[(m, "doctor")]["wer_pct"]
        )
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    for metric, stem in [
        ("wer_pct", "R01_doctor_patient_wer"),
        ("cer_pct", "R02_doctor_patient_cer")
    ]:

        doctor = [
            float(scores[(m, "doctor")][metric])
            for m in models
        ]

        patient = [
            float(scores[(m, "patient")][metric])
            for m in models
        ]

        y = np.arange(len(models))

        fig, ax = plt.subplots(figsize=(13, 10))

        bars1 = ax.barh(
            y - 0.19,
            doctor,
            height=0.36,
            color="#39799D",
            label="Doctor"
        )

        bars2 = ax.barh(
            y + 0.19,
            patient,
            height=0.36,
            color="#D39A38",
            label="Patient"
        )

        ax.bar_label(
            bars1,
            fmt="%.2f%%",
            padding=4,
            fontsize=9
        )

        ax.bar_label(
            bars2,
            fmt="%.2f%%",
            padding=4,
            fontsize=9
        )

        ax.set_yticks(y, [LABELS[m] for m in models])
        ax.invert_yaxis()

        ax.set_xlim(
            0,
            1.15 * max(doctor + patient)
        )

        name = metric.split("_")[0].upper()

        ax.set_title(
            f"{name} by known speaker role",
            fontsize=16
        )

        ax.set_xlabel(
            "Error rate (%) - lower is better"
        )

        ax.legend(loc="lower right")

        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

        fig.text(
            0.5,
            0.035,
            "12 development consultations; 24 role-separated "
            "recordings.\nKnown speaker roles supplied externally; "
            "automatic speaker attribution not evaluated.",
            ha="center",
            fontsize=10
        )

        fig.tight_layout(rect=[0, 0.10, 1, 0.98])

        for extension in ["png", "svg"]:

            dest = OUTPUT / f"{stem}.{extension}"

            fig.savefig(
                dest,
                dpi=220,
                bbox_inches="tight"
            )

            print("Created:", dest.name)

        plt.close(fig)

    files = sorted(OUTPUT.glob("*"))

    assert len(files) == 4

    manifest = {
        "status": "PASS",
        "figures": 2,
        "files": {
            p.name: sha256(p)
            for p in files
        },
        "automatic_role_attribution_evaluated": False,
        "reserved_evaluation_cases_used": False
    }

    with (
        OUTPUT / "figure_verification_v1.json"
    ).open("x", encoding="utf-8") as f:

        json.dump(manifest, f, indent=2)

    print("\nSPEAKER-ROLE VISUALIZATION: PASS")


if __name__ == "__main__":
    main()
