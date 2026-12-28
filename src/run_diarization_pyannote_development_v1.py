"""Offline speaker diarization on frozen mixed development audio."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
import warnings
import wave

from pathlib import Path
from importlib.metadata import version

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

ROOT = Path(
    "results/asr/speaker_attribution_mixed_dev_v1"
)

OUTPUT = ROOT / "pyannote_full_v1"

CASES = (
    "day3_consultation06",
    "day2_consultation07",
    "day1_consultation07"
)

MODEL_ID = "pyannote/speaker-diarization-community-1"

REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def extract(annotation, duration):

    rows = []

    if hasattr(annotation, "itertracks"):

        items = (
            (segment, speaker)
            for segment, _, speaker in
            annotation.itertracks(yield_label=True)
        )

    else:

        items = iter(annotation)

    for segment, speaker in items:

        start = float(segment.start)
        end = float(segment.end)

        assert math.isfinite(start)
        assert math.isfinite(end)
        assert 0 <= start < end <= duration + 0.1

        rows.append({
            "speaker": str(speaker),
            "start_seconds": start,
            "end_seconds": end
        })

    assert rows

    return sorted(
        rows,
        key=lambda r: (
            r["start_seconds"],
            r["end_seconds"],
            r["speaker"]
        )
    )


def validate_segments(regular, exclusive, duration):

    for group in (regular, exclusive):

        assert group

        for row in group:

            start = row["start_seconds"]
            end = row["end_seconds"]

            assert math.isfinite(start)
            assert math.isfinite(end)
            assert 0 <= start < end <= duration + 0.1

    speakers = sorted({
        r["speaker"] for r in regular
    })

    exclusive_speakers = {
        r["speaker"] for r in exclusive
    }

    assert exclusive_speakers <= set(speakers)

    ordered = sorted(
        exclusive,
        key=lambda r: r["start_seconds"]
    )

    overlaps = sum(
        1 for previous, current in zip(
            ordered, ordered[1:]
        )
        if current["start_seconds"]
        < previous["end_seconds"] - 0.000001
    )

    return {
        "speaker_count": len(speakers),
        "speakers": speakers,
        "exclusive_overlaps": overlaps,
        "status": (
            "PASS"
            if len(speakers) == 2 and overlaps == 0
            else "REVIEW"
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case-id",
        choices=CASES
    )

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    split = read_json(
        Path("configs/primock57_split_v1.json")
    )

    assert set(CASES) <= set(split["development"])

    assert not set(CASES) & set(
        split["evaluation_reserved"]
    )

    model = read_json(
        ROOT / "diarization_model_manifest_v1.json"
    )

    assert model["model_id"] == MODEL_ID
    assert model["revision"] == REVISION

    assert Path(
        model["local_model_path"]
    ).exists()

    smoke = read_json(
        ROOT / "pyannote_smoke_60s_v1.json"
    )

    assert smoke["status"] == "PASS"
    assert smoke["revision"] == REVISION

    manifest = read_json(
        ROOT / "input_manifest_v1.json"
    )

    review = read_json(
        ROOT / "listening_review_v1.json"
    )

    assert review["status"] == "PASS"

    recordings = {
        row["case_id"]: row
        for row in manifest["recordings"]
    }

    reviews = {
        row["case_id"]: row
        for row in review["recordings"]
    }

    assert set(recordings) == set(CASES)
    assert set(reviews) == set(CASES)

    selected = (
        [args.case_id]
        if args.case_id else list(CASES)
    )

    pending = []

    for case in selected:

        row = recordings[case]
        audio = ROOT / row["mixed_recording"]

        digest = sha256(audio)

        assert digest == row["mixed_sha256"]

        assert digest == reviews[case]["mixed_sha256"]

        assert reviews[case]["review_status"] == "PASS"

        with wave.open(str(audio), "rb") as wav:

            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == 16000

            duration = (
                wav.getnframes()
                / wav.getframerate()
            )

        assert abs(
            duration - row["duration_seconds"]
        ) < 0.001

        destination = OUTPUT / f"{case}.json"

        assert subprocess.run(
            [
                "git", "check-ignore", "-q",
                destination.as_posix()
            ]
        ).returncode == 0

        if destination.exists():

            existing = read_json(destination)

            assert existing["case_id"] == case
            assert existing["audio_sha256"] == digest
            assert existing["revision"] == REVISION
            assert existing["status"] == "PASS"

            assert validate_segments(
                existing["regular_segments"],
                existing["exclusive_segments"],
                duration
            )["status"] == "PASS"

            print(case, "| COMPLETED")

        else:

            pending.append(
                (case, row, audio, destination)
            )

            print(case, "| PENDING")

    print("\nSelected recordings:", len(selected))
    print("Pending recordings:", len(pending))

    seconds = sum(
        row["duration_seconds"]
        for _, row, _, _ in pending
    )

    print("Pending audio seconds:", round(seconds, 2))

    print(
        "Estimated CPU minutes:",
        round(seconds * 2.0127 / 60, 2)
    )

    print("Reserved cases used: False")

    if not args.execute:

        print("\nDIARIZATION DRY RUN: PASS")
        return

    if not pending:

        print("\nNo pending recordings.")
        return

    import numpy as np
    import torch

    from pyannote.audio import Pipeline

    assert version("pyannote.audio") == "4.2.0"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\nLoading local model...", flush=True)

    load_start = time.perf_counter()

    pipeline = Pipeline.from_pretrained(
        model["local_model_path"]
    )

    pipeline.to(torch.device("cpu"))

    load_seconds = time.perf_counter() - load_start

    print("Model load seconds:", round(load_seconds, 2))

    for case, row, audio, destination in pending:

        duration = row["duration_seconds"]

        with wave.open(str(audio), "rb") as wav:

            samples = wav.readframes(
                wav.getnframes()
            )

        waveform = torch.from_numpy(
            np.frombuffer(
                samples,
                dtype="<i2"
            ).astype(np.float32) / 32768
        ).unsqueeze(0)

        assert waveform.shape[1] == round(
            duration * 16000
        )

        print("\nProcessing:", case, flush=True)

        started = time.perf_counter()

        with warnings.catch_warnings(record=True) as captured:

            warnings.simplefilter("always")

            output = pipeline(
                {
                    "waveform": waveform,
                    "sample_rate": 16000
                },
                num_speakers=2
            )

        elapsed = time.perf_counter() - started

        regular = extract(
            output.speaker_diarization,
            duration
        )

        exclusive = extract(
            output.exclusive_speaker_diarization,
            duration
        )

        quality = validate_segments(
            regular,
            exclusive,
            duration
        )

        summary = {
            "case_id": case,
            "model_id": MODEL_ID,
            "revision": REVISION,
            "audio_sha256": row["mixed_sha256"],
            "duration_seconds": duration,
            "device": "cpu",
            "pyannote_version": version("pyannote.audio"),
            "torch_version": torch.__version__,
            "speaker_count_supplied": True,
            "expected_speaker_count": 2,
            "model_load_seconds_shared": load_seconds,
            "inference_seconds": elapsed,
            "real_time_factor": elapsed / duration,
            "regular_segments": regular,
            "exclusive_segments": exclusive,
            "warnings": [
                str(w.message) for w in captured
            ],
            "automatic_semantic_role_identification_evaluated": False,
            "reserved_cases_used": False,
            **quality
        }

        with destination.open(
            "x", encoding="utf-8"
        ) as f:

            json.dump(summary, f, indent=2)

        print("Speakers:", quality["speaker_count"])
        print("Regular segments:", len(regular))
        print("Exclusive segments:", len(exclusive))
        print("Exclusive overlaps:", quality["exclusive_overlaps"])
        print("Warnings:", len(captured))
        print("Inference seconds:", round(elapsed, 2))
        print("RTF:", round(elapsed / duration, 4))
        print("Status:", quality["status"])
        print("Saved:", destination)

        if quality["status"] != "PASS":

            raise RuntimeError(
                "Diarization output requires review."
            )

    print("\nPYANNOTE DEVELOPMENT DIARIZATION: PASS")


if __name__ == "__main__":
    main()
