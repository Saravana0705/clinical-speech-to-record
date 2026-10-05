from pathlib import Path
import csv
import json
import subprocess
import wave

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data" / "raw" / "primock57"
OUTPUT = PROJECT_ROOT / "data" / "manifests"
OUTPUT.mkdir(parents=True, exist_ok=True)

dataset_commit = subprocess.check_output(
    ["git", "-C", str(DATASET), "rev-parse", "HEAD"],
    text=True,
).strip()

note_files = sorted((DATASET / "notes").glob("*.json"))
if len(note_files) != 57:
    raise SystemExit(f"Expected 57 note files, found {len(note_files)}")

rows = []
required_keys = {
    "day", "consultation", "presenting_complaint", "note", "highlights"
}

for note_path in note_files:
    case_id = note_path.stem
    reference = json.loads(note_path.read_text(encoding="utf-8-sig"))

    if not isinstance(reference, dict):
        raise ValueError(f"{case_id}: note JSON must be an object")

    missing_keys = required_keys - reference.keys()
    if missing_keys:
        raise ValueError(f"{case_id}: missing keys {sorted(missing_keys)}")

    if not isinstance(reference["note"], str) or not reference["note"].strip():
        raise ValueError(f"{case_id}: reference note is empty or not text")

    row = {
        "case_id": case_id,
        "dataset_commit": dataset_commit,
        "note_path": note_path.relative_to(PROJECT_ROOT).as_posix(),
    }

    for role in ("doctor", "patient"):
        audio_path = DATASET / "audio" / f"{case_id}_{role}.wav"
        transcript_path = (
            DATASET / "transcripts" / f"{case_id}_{role}.TextGrid"
        )

        for path in (audio_path, transcript_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{case_id}: missing or empty file {path.name}")

        with wave.open(str(audio_path), "rb") as audio:
            row[f"{role}_duration_seconds"] = round(
                audio.getnframes() / audio.getframerate(), 6
            )
            row[f"{role}_sample_rate_hz"] = audio.getframerate()
            row[f"{role}_bit_depth"] = audio.getsampwidth() * 8
            row[f"{role}_channels"] = audio.getnchannels()

        row[f"{role}_audio_path"] = (
            audio_path.relative_to(PROJECT_ROOT).as_posix()
        )
        row[f"{role}_transcript_path"] = (
            transcript_path.relative_to(PROJECT_ROOT).as_posix()
        )

    # Assign the split only after agreeing on the evaluation design.
    row["split"] = "unassigned"
    rows.append(row)

output_path = OUTPUT / "primock57_manifest.csv"

with output_path.open("w", encoding="utf-8", newline="") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"Manifest saved: {output_path}")
print(f"Consultation rows: {len(rows)}")
print(f"Dataset commit: {dataset_commit}")
print("Reference JSON checks: passed")
print("All splits: unassigned")