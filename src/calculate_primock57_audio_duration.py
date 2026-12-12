
import json
import wave
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = PROJECT_ROOT / "data/raw/primock57/audio"
SPLIT_FILE = PROJECT_ROOT / "configs/primock57_split_v1.json"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results/evaluation/dataset_statistics"
    / "primock57_audio_duration_v1.json"
)


def get_audio_duration(audio_path):
    """Calculate WAV duration from file metadata."""
    with wave.open(str(audio_path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def summarize_partition(case_ids, case_durations):
    """Calculate aggregate duration for a dataset partition."""
    doctor_seconds = sum(
        case_durations[case_id]["doctor_seconds"]
        for case_id in case_ids
    )

    patient_seconds = sum(
        case_durations[case_id]["patient_seconds"]
        for case_id in case_ids
    )

    total_seconds = doctor_seconds + patient_seconds

    return {
        "consultations": len(case_ids),
        "audio_files": len(case_ids) * 2,
        "doctor_audio_hours": round(doctor_seconds / 3600, 6),
        "patient_audio_hours": round(patient_seconds / 3600, 6),
        "total_audio_seconds": round(total_seconds, 6),
        "total_audio_minutes": round(total_seconds / 60, 6),
        "total_audio_hours": round(total_seconds / 3600, 6),
        "average_audio_minutes_per_case": round(
            total_seconds / 60 / len(case_ids), 4
        ),
    }


def main():
    with SPLIT_FILE.open("r", encoding="utf-8") as file:
        split = json.load(file)

    development = set(split["development"])
    pilot = set(split["pilot"])
    reserved = set(split["evaluation_reserved"])

    # Validate existing dataset split.
    assert len(split["development"]) == len(development) == 12
    assert len(split["pilot"]) == len(pilot) == 5
    assert len(split["evaluation_reserved"]) == len(reserved) == 45

    assert pilot.issubset(development)
    assert development.isdisjoint(reserved)

    all_cases = development | reserved
    assert len(all_cases) == 57

    expected_files = {
        f"{case_id}_{role}.wav"
        for case_id in all_cases
        for role in ("doctor", "patient")
    }

    actual_files = {
        path.name for path in AUDIO_DIR.glob("*.wav")
    }

    missing_files = expected_files - actual_files
    unexpected_files = actual_files - expected_files

    if missing_files or unexpected_files:
        raise ValueError(
            f"Missing files: {sorted(missing_files)}\n"
            f"Unexpected files: {sorted(unexpected_files)}"
        )

    case_durations = {}

    for case_id in sorted(all_cases):
        doctor_path = AUDIO_DIR / f"{case_id}_doctor.wav"
        patient_path = AUDIO_DIR / f"{case_id}_patient.wav"

        doctor_seconds = get_audio_duration(doctor_path)
        patient_seconds = get_audio_duration(patient_path)

        case_durations[case_id] = {
            "doctor_seconds": doctor_seconds,
            "patient_seconds": patient_seconds,
        }

    partitions = {
        "smoke_test": ["day1_consultation08"],
        "pilot": sorted(pilot),
        "development": sorted(development),
        "development_excluding_pilot": sorted(
            development - pilot
        ),
        "evaluation_reserved": sorted(reserved),
        "entire_dataset": sorted(all_cases),
    }

    summary = {
        name: summarize_partition(ids, case_durations)
        for name, ids in partitions.items()
    }

    report = {
        "dataset": "PriMock57",
        "dataset_commit": split.get("dataset_commit"),
        "split_file": str(
            SPLIT_FILE.relative_to(PROJECT_ROOT)
        ),
        "duration_method": "WAV frame count / sample rate",
        "billing_assumption": (
            "Doctor and patient recordings submitted separately"
        ),
        "total_wav_files": len(actual_files),
        "split_validation": "PASS",
        "partitions": summary,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nPriMock57 Audio Duration Summary")
    print("=" * 80)
    print("Dataset split validation: PASS")
    print(f"Total WAV files: {len(actual_files)}")
    print("-" * 80)

    for name, stats in summary.items():
        print(f"\nPartition: {name}")
        print(f"Consultations: {stats['consultations']}")
        print(f"Audio files: {stats['audio_files']}")
        print(f"Doctor hours: {stats['doctor_audio_hours']:.4f}")
        print(f"Patient hours: {stats['patient_audio_hours']:.4f}")
        print(f"Total minutes: {stats['total_audio_minutes']:.2f}")
        print(f"Total hours: {stats['total_audio_hours']:.4f}")

    print("\n" + "=" * 80)
    print(f"Report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
