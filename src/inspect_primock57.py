from pathlib import Path
import wave

# Resolve paths relative to this script's project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data" / "raw" / "primock57"

if not DATASET.is_dir():
    raise SystemExit(f"Dataset folder not found: {DATASET}")

audio_files = sorted((DATASET / "audio").glob("*.wav"))
transcript_files = sorted((DATASET / "transcripts").glob("*.TextGrid"))
note_files = sorted((DATASET / "notes").glob("*.json"))

# Include IDs from all three sources so missing audio is also detected.
case_ids = set()
for path in audio_files + transcript_files:
    case_ids.add(path.stem.rsplit("_", 1)[0])
case_ids.update(path.stem for path in note_files)

print(f"Consultation IDs: {len(case_ids)}")
print(f"Audio files: {len(audio_files)}")
print(f"Transcript files: {len(transcript_files)}")
print(f"Note files: {len(note_files)}")

missing = []
for case_id in sorted(case_ids):
    expected = [
        DATASET / "audio" / f"{case_id}_doctor.wav",
        DATASET / "audio" / f"{case_id}_patient.wav",
        DATASET / "transcripts" / f"{case_id}_doctor.TextGrid",
        DATASET / "transcripts" / f"{case_id}_patient.TextGrid",
        DATASET / "notes" / f"{case_id}.json",
    ]
    missing.extend(str(path.relative_to(DATASET))
                   for path in expected if not path.is_file())

formats = set()
durations = {}
errors = []

for path in audio_files:
    try:
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            formats.add((
                rate,
                audio.getsampwidth() * 8,
                audio.getnchannels(),
            ))
            durations[path.stem] = audio.getnframes() / rate
    except (wave.Error, OSError, EOFError, ZeroDivisionError) as error:
        errors.append(f"{path.name}: {error}")

print("\nAudio formats (sample rate Hz, bit depth, channels):")
for audio_format in sorted(formats):
    print(audio_format)

print(f"\nTotal duration across audio files: "
      f"{sum(durations.values()) / 3600:.3f} hours")
print(f"Missing expected files: {len(missing)}")
print(f"Audio metadata errors: {len(errors)}")

for issue in missing + errors:
    print(issue)

# Compare recorded lengths; equal lengths alone do not prove synchronization.
print("\nDoctor/patient duration differences greater than 0.1 seconds:")
differences = 0
for case_id in sorted(case_ids):
    doctor = durations.get(f"{case_id}_doctor")
    patient = durations.get(f"{case_id}_patient")
    if doctor is not None and patient is not None:
        difference = abs(doctor - patient)
        if difference > 0.1:
            differences += 1
            print(f"{case_id}: {difference:.3f} seconds")
print(f"Pairs exceeding threshold: {differences}")