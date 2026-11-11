from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
import wave

from faster_whisper import WhisperModel
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/raw/primock57"
SPLIT_PATH = ROOT / "configs/primock57_split_v1.json"
MODEL_CONFIG = ROOT / "configs/asr_small_en_model_v1.json"

parser = argparse.ArgumentParser(
    description="Run separate-speaker ASR on a configured pilot case."
)
parser.add_argument("--case-id", default="day1_consultation08")
parser.add_argument(
    "--word-timestamps",
    action="store_true",
    help="Save estimated timestamps for individual words.",
)
parser.add_argument(
    "--run-id",
    help="Optional suffix for a separate run directory, for example smoke_20261110_01.",
)
args = parser.parse_args()
if args.run_id is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", args.run_id):
    parser.error("--run-id must be 1–48 lowercase letters, digits, underscores or hyphens "
                 "and start with a letter or digit.")
case_id = args.case_id

split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
if case_id not in split["pilot"]:
    raise ValueError("Only configured pilot cases are allowed.")

experiment_id = (
    "small_en_cpu_int8_words_v2"
    if args.word_timestamps
    else "small_en_cpu_int8_v1"
)
if args.run_id:
    experiment_id = f"{experiment_id}_{args.run_id}"
output_dir = ROOT / "results/asr" / experiment_id / case_id

if output_dir.exists():
    raise SystemExit(
        f"Output directory already exists: {output_dir}\n"
        "Preserve the existing run before attempting another."
    )

# Validate inputs before downloading or loading the model.
audio_paths = {}
durations = {}
for role in ("doctor", "patient"):
    path = DATASET / "audio" / f"{case_id}_{role}.wav"
    with wave.open(str(path), "rb") as audio:
        audio_format = (
            audio.getframerate(),
            audio.getsampwidth(),
            audio.getnchannels(),
        )
        if audio_format != (16000, 2, 1):
            raise ValueError(f"{path.name}: unexpected format {audio_format}")
        durations[role] = audio.getnframes() / audio.getframerate()
    audio_paths[role] = path

# Record the model revision once and reuse that exact version.
repo_id = "Systran/faster-whisper-small.en"
if MODEL_CONFIG.exists():
    model_config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    if model_config["repo_id"] != repo_id:
        raise ValueError("Unexpected model repository in configuration.")
else:
    revision = HfApi().model_info(repo_id).sha
    model_config = {"repo_id": repo_id, "revision": revision}
    MODEL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CONFIG.write_text(
        json.dumps(model_config, indent=2) + "\n",
        encoding="utf-8",
    )

print("Downloading/checking model files...", flush=True)
model_path = snapshot_download(
    repo_id=model_config["repo_id"],
    revision=model_config["revision"],
    cache_dir=str(ROOT / "models/huggingface"),
    allow_patterns=[
        "config.json", "model.bin", "tokenizer.json", "vocabulary.txt"
    ],
)

print("Loading model on CPU...", flush=True)
load_started = time.perf_counter()
model = WhisperModel(
    model_path,
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
    num_workers=1,
    local_files_only=True,
)
load_seconds = time.perf_counter() - load_started

settings = {
    "language": "en",
    "task": "transcribe",
    "beam_size": 5,
    "temperature": 0.0,
    "vad_filter": True,
    "vad_parameters": {"min_silence_duration_ms": 500},
    "condition_on_previous_text": True,
    "word_timestamps": args.word_timestamps,
    "initial_prompt": None,
}

output_dir.mkdir(parents=True)
all_segments = []
role_results = {}

for role in ("doctor", "patient"):
    path = audio_paths[role]
    print(f"Transcribing {role}...", flush=True)
    started = time.perf_counter()

    segment_iterator, info = model.transcribe(str(path), **settings)

    # Iterate fully so runtime includes the actual transcription.
    role_segments = []
    for index, segment in enumerate(segment_iterator, start=1):
        role_segments.append({
            "segment_id": f"{case_id}_{role}_{index:04d}",
            "speaker": role,
            "start_seconds": segment.start,
            "end_seconds": segment.end,
            "text": segment.text,
            "avg_logprob": segment.avg_logprob,
            "no_speech_prob": segment.no_speech_prob,
            "words": [
                {
                    "start_seconds": word.start,
                    "end_seconds": word.end,
                    "text": word.word,
                    "probability": word.probability,
                }
                for word in (segment.words or [])
            ],
        })

    elapsed = time.perf_counter() - started
    role_results[role] = {
        "audio_path": path.relative_to(ROOT).as_posix(),
        "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "audio_duration_seconds": durations[role],
        "duration_after_vad_seconds": info.duration_after_vad,
        "runtime_seconds": elapsed,
        "real_time_factor": elapsed / durations[role],
        "segment_count": len(role_segments),
        "segments": role_segments,
    }

    # Save each role immediately to retain a completed speaker result.
    (output_dir / f"{role}_asr.json").write_text(
        json.dumps(role_results[role], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    all_segments.extend(role_segments)

    print(
        f"{role}: {len(role_segments)} segments, "
        f"{elapsed:.1f} seconds, "
        f"RTF={elapsed / durations[role]:.3f}",
        flush=True,
    )

all_segments.sort(key=lambda item: (
    item["start_seconds"], item["end_seconds"], item["speaker"]
))

project_commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()
working_tree = subprocess.check_output(
    ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
).strip()

if args.word_timestamps:
    word_timeline = []

    for segment in all_segments:
        for index, word in enumerate(segment["words"], start=1):
            word_timeline.append({
                "word_id": f"{segment['segment_id']}_word_{index:04d}",
                "segment_id": segment["segment_id"],
                "speaker": segment["speaker"],
                **word,
            })

    word_timeline.sort(key=lambda item: (
        item["start_seconds"],
        item["end_seconds"],
        item["speaker"],
        item["word_id"],
    ))

    (output_dir / "asr_words.json").write_text(
        json.dumps(word_timeline, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "asr_words.txt").write_text(
        "\n".join(
            f"[{word['start_seconds']:.3f}-{word['end_seconds']:.3f}] "
            f"{word['speaker'].upper()}: {word['text']}"
            for word in word_timeline
        ) + "\n",
        encoding="utf-8",
    )

    print(f"Words saved: {len(word_timeline)}", flush=True)

record = {
    "case_id": case_id,
    "condition": "asr_separate_speakers",
    "speaker_role_source": "audio_filename",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "dataset_commit": split["dataset_commit"],
    "project_commit": project_commit,
    "working_tree_dirty": bool(working_tree),
    "model": model_config,
    "device": "cpu",
    "compute_type": "int8",
    "cpu_threads": 4,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "processor": platform.processor(),
    "packages": {
        name: version(name)
        for name in (
            "faster-whisper", "ctranslate2", "huggingface-hub", "av"
        )
    },
    "transcription_settings": settings,
    "model_load_seconds": load_seconds,
    "roles": role_results,
    "segments": all_segments,
    "experiment_id": experiment_id,
}

(output_dir / "asr_transcript.json").write_text(
    json.dumps(record, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
(output_dir / "asr_transcript.txt").write_text(
    "\n".join(
        f"[{item['start_seconds']:.3f}-{item['end_seconds']:.3f}] "
        f"{item['speaker'].upper()}: {item['text']}"
        for item in all_segments
    ) + "\n",
    encoding="utf-8",
)

print(f"\nCompleted: {case_id}")
print(f"Model revision: {model_config['revision']}")
print(f"Outputs: {output_dir}")