"""Extend the existing locked CPU ASR baseline to seven non-pilot development cases.
No pilot reruns, reserved evaluation cases, setting changes or new model revision.
"""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import platform
import subprocess
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/raw/primock57'
SPLIT_PATH = ROOT / 'configs/primock57_split_v1.json'
MODEL_CONFIG = ROOT / 'configs/asr_small_en_model_v1.json'
EXPERIMENT = 'small_en_cpu_int8_words_v2'
DATASET_COMMIT = 'cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5'
REMAINING = ('day1_consultation07', 'day1_consultation09', 'day2_consultation08',
             'day3_consultation04', 'day4_consultation02', 'day5_consultation02', 'day5_consultation06')
PILOT = ('day1_consultation08', 'day2_consultation07', 'day3_consultation06',
         'day4_consultation04', 'day5_consultation08')
PACKAGE_NAMES = ('faster-whisper', 'ctranslate2', 'huggingface-hub', 'av')
SETTINGS = {'language': 'en', 'task': 'transcribe', 'beam_size': 5, 'temperature': 0.0, 'vad_filter': True, 'vad_parameters': {'min_silence_duration_ms': 500}, 'condition_on_previous_text': True, 'word_timestamps': True, 'initial_prompt': None}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def check_context(require_clean=True):
    split = read(SPLIT_PATH)
    if (split['dataset_commit'] != DATASET_COMMIT or set(split['pilot']) != set(PILOT)
            or set(split['development']) != set(PILOT) | set(REMAINING)
            or set(split['evaluation_reserved']) & set(split['development'])):
        raise ValueError('Split differs from the checked 12-development / 5-pilot allocation')
    if require_clean and git('status', '--porcelain'):
        raise ValueError('Commit pending code/notebook changes before ASR generation')
    model = read(MODEL_CONFIG)
    if model.get('repo_id') != 'Systran/faster-whisper-small.en' or not model.get('revision'):
        raise ValueError('Existing locked small.en model configuration required')
    packages = {name: version(name) for name in PACKAGE_NAMES}
    baselines = []
    for case in PILOT:
        path = ROOT / 'results/asr' / EXPERIMENT / case / 'asr_transcript.json'
        meta = read(path)
        if (meta['case_id'] != case or meta['dataset_commit'] != DATASET_COMMIT
                or meta['experiment_id'] != EXPERIMENT or meta['model'] != model
                or meta['device'] != 'cpu' or meta['compute_type'] != 'int8'
                or meta['cpu_threads'] != 4 or meta['transcription_settings'] != SETTINGS):
            raise ValueError('Pilot baseline model/settings mismatch: ' + case)
        if meta['packages'] != packages:
            raise ValueError('Installed ASR package versions differ from pilot: ' + case)
        if meta['python'] != platform.python_version():
            raise ValueError('Python version differs from the pilot baseline: ' + case)
        baselines.append(dict(case_id=case, metadata_sha256=sha(path), project_commit=meta['project_commit']))
    return split, model, baselines


def check_case(case_id):
    if case_id not in REMAINING:
        raise ValueError('Only the seven remaining non-pilot development cases are allowed')
    output = ROOT / 'results/asr' / EXPERIMENT / case_id
    if output.exists():
        raise FileExistsError(f'Preserve existing run/partial folder: {output}')
    paths, durations = {}, {}
    for role in ('doctor', 'patient'):
        path = DATASET / 'audio' / f'{case_id}_{role}.wav'
        with wave.open(str(path), 'rb') as audio:
            if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
                raise ValueError('Expected mono 16 kHz PCM16 WAV: ' + str(path))
            durations[role] = audio.getnframes() / audio.getframerate()
            if durations[role] <= 0:
                raise ValueError('Empty audio: ' + str(path))
        paths[role] = path
    return output, paths, durations


def preflight():
    check_context()
    for case_id in REMAINING:
        _, _, durations = check_case(case_id)
        print(case_id, 'READY', ', '.join(f'{r}: {d/60:.1f} min' for r,d in durations.items()))
    print('7/7 cases ready. No model loaded and no transcription started.')


def run_case(case_id):
    split, model_config, baseline_locks = check_context()
    output_dir, audio_paths, durations = check_case(case_id)
    project_commit_at_start = git('rev-parse', 'HEAD')
    # Use exactly the same model snapshot/cache as the CPU pilot. Refuse to
    # select a current upstream revision or download another model implicitly.
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    print('Checking the existing pinned model cache...', flush=True)
    model_path = snapshot_download(
        repo_id=model_config['repo_id'], revision=model_config['revision'],
        cache_dir=str(ROOT / 'models/huggingface'), local_files_only=True,
        allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.txt'])
    print('Loading the same small.en CPU int8 model...', flush=True)
    load_started = time.perf_counter()
    model = WhisperModel(model_path, device='cpu', compute_type='int8',
        cpu_threads=4, num_workers=1, local_files_only=True)
    load_seconds = time.perf_counter() - load_started
    settings = dict(SETTINGS)
    experiment_id = EXPERIMENT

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

    if True:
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
        "runner_sha256": sha(Path(__file__)),
        "baseline_locks": baseline_locks,
        "scope": "remaining_nonpilot_development",
        "project_commit_at_start": project_commit_at_start,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true', help='Check seven cases without loading/transcribing')
    group.add_argument('--case-id', choices=REMAINING, help='Run one new case with fixed word-timestamp settings')
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        run_case(args.case_id)


if __name__ == '__main__':
    main()
