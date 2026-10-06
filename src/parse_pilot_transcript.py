from pathlib import Path
from collections import Counter
from importlib.metadata import version
import hashlib
import json
import math
import wave
import argparse

from praatio import textgrid

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/raw/primock57"
CONFIG = ROOT / "configs/primock57_split_v1.json"

argument_parser = argparse.ArgumentParser(
    description="Parse a configured PriMock57 pilot consultation."
)
argument_parser.add_argument(
    "--case-id",
    default="day1_consultation08",
)
CASE_ID = argument_parser.parse_args().case_id


split = json.loads(CONFIG.read_text(encoding="utf-8"))
if CASE_ID not in split["pilot"]:
    raise ValueError("This script is restricted to configured pilot cases.")

utterances = []
sources = []
counts = {}

for role in ("doctor", "patient"):
    transcript_path = DATASET / "transcripts" / f"{CASE_ID}_{role}.TextGrid"
    audio_path = DATASET / "audio" / f"{CASE_ID}_{role}.wav"

    with wave.open(str(audio_path), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()

    grid = textgrid.openTextgrid(
        str(transcript_path), includeEmptyIntervals=True
    )

    if tuple(grid.tierNames) != ("Speaker",):
        raise ValueError(f"{role}: unexpected tiers {grid.tierNames}")

    tier = grid.getTier("Speaker")
    if not isinstance(tier, textgrid.IntervalTier):
        raise ValueError(f"{role}: expected an IntervalTier")

    empty_count = 0
    previous_end = None

    for index, entry in enumerate(tier.entries, start=1):
        start, end, label = entry

        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end <= duration + 0.1
        ):
            raise ValueError(f"{role}, interval {index}: invalid timing")

        if previous_end is not None and start < previous_end - 0.000001:
            raise ValueError(f"{role}, interval {index}: within-tier overlap")
        previous_end = end

        # Empty annotations are excluded from the conversation view.
        if not label.strip():
            empty_count += 1
            continue

        utterances.append({
            "utterance_id": f"{CASE_ID}_{role}_{index:04d}",
            "speaker": role,
            "start_seconds": start,
            "end_seconds": end,
            "text": label,
            "contains_unsure_tag": "<UNSURE>" in label,
            "contains_unintelligible_tag": "<UNIN/>" in label,
            "contains_inaudible_speech_tag": "<INAUDIBLE_SPEECH/>" in label,
            "source_interval_index": index,
            "source_path": transcript_path.relative_to(ROOT).as_posix(),
        })

    counts[role] = {
        "total_intervals": len(tier.entries),
        "empty_intervals": empty_count,
        "utterances": len(tier.entries) - empty_count,
    }
    sources.append({
        "speaker": role,
        "path": transcript_path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(transcript_path.read_bytes()).hexdigest(),
        "audio_duration_seconds": duration,
    })

# Sort by start time; cross-speaker overlaps remain unchanged.
utterances.sort(key=lambda item: (
    item["start_seconds"], item["end_seconds"], item["speaker"]
))

record = {
    "case_id": CASE_ID,
    "condition": "reference_transcript",
    "dataset_commit": split["dataset_commit"],
    "parser": f"praatio {version('praatio')}",
    "sources": sources,
    "interval_counts": counts,
    "utterances": utterances,
}

output_dir = ROOT / "data/processed/primock57/pilot"
output_dir.mkdir(parents=True, exist_ok=True)

json_path = output_dir / f"{CASE_ID}_reference_transcript.json"
text_path = output_dir / f"{CASE_ID}_reference_transcript.txt"

json_path.write_text(
    json.dumps(record, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
text_path.write_text(
    "\n".join(
        f"[{item['start_seconds']:.3f}-{item['end_seconds']:.3f}] "
        f"{item['speaker'].upper()}: {item['text']}"
        for item in utterances
    ) + "\n",
    encoding="utf-8",
)

print(f"Case: {CASE_ID}")
print(f"Parser: {record['parser']}")
print("Interval counts:", counts)
print("Utterances by speaker:", dict(Counter(
    item["speaker"] for item in utterances
)))
print("Utterances with uncertainty tags:", sum(
    item["contains_unsure_tag"] for item in utterances
))
print("Utterances with unintelligible tags:", sum(
    item["contains_unintelligible_tag"] for item in utterances
))
print(f"JSON saved: {json_path}")
print(f"Readable transcript saved: {text_path}")