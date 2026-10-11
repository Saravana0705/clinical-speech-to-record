from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import math
import re
import subprocess
import unicodedata

import jiwer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/primock57_split_v1.json"
REFERENCE_DIR = ROOT / "data/processed/primock57/pilot"
ASR_DIR = ROOT / "results/asr/small_en_cpu_int8_words_v2"
OUTPUT = ROOT / "results/evaluation/asr_clear_intervals_v1"

TAGS = ("<UNSURE>", "<UNIN/>", "<INAUDIBLE_SPEECH/>")

policy = {
    "policy_id": "clear_intervals_v1",
    "status": "provisional_pending_audio_timing_review",
    "exclusion": "Entire reference interval containing any uncertainty tag",
    "hypothesis_exclusion": "Word midpoint in same-speaker excluded interval",
    "interval_boundary": "start inclusive, end exclusive",
    "normalization": (
        "Unicode NFKC; lowercase; normalize apostrophes; "
        "retain letters, digits and internal apostrophes; "
        "discard other punctuation; collapse whitespace"
    ),
    "numbers": "No conversion between digits and written numbers",
    "fillers": "Retained",
    "hypothesis_order": "Original segment and word order within speaker",
    "aggregation": "Sum S, D, I and reference words across speakers/cases",
    "silence": "Hypothesis words outside excluded intervals remain scorable",
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_time(start, end, duration):
    if not (
        math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start <= end <= duration + 0.1
    ):
        raise ValueError(f"Invalid timing: {start}, {end}")


if OUTPUT.exists():
    raise SystemExit(f"Preserve existing results before rerunning: {OUTPUT}")

split = json.loads(CONFIG.read_text(encoding="utf-8"))
rows = []
inputs = []

for case_id in split["pilot"]:
    reference_path = REFERENCE_DIR / f"{case_id}_reference_transcript.json"
    asr_path = ASR_DIR / case_id / "asr_transcript.json"

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    asr = json.loads(asr_path.read_text(encoding="utf-8"))

    if reference["case_id"] != case_id or asr["case_id"] != case_id:
        raise ValueError(f"{case_id}: case ID mismatch")

    if not (
        reference["dataset_commit"]
        == asr["dataset_commit"]
        == split["dataset_commit"]
    ):
        raise ValueError(f"{case_id}: dataset version mismatch")

    if not asr["transcription_settings"]["word_timestamps"]:
        raise ValueError(f"{case_id}: word timestamps required")

    inputs.append({
        "case_id": case_id,
        "reference_sha256": sha256(reference_path),
        "asr_sha256": sha256(asr_path),
        "asr_project_commit": asr["project_commit"],
        "asr_model": asr["model"],
        "asr_settings": asr["transcription_settings"],
    })

    for role in ("doctor", "patient"):
        duration = asr["roles"][role]["audio_duration_seconds"]
        utterances = [
            u for u in reference["utterances"] if u["speaker"] == role
        ]

        excluded = []
        retained_text = []
        excluded_count = 0
        annotated_seconds = 0.0

        for utterance in utterances:
            start = utterance["start_seconds"]
            end = utterance["end_seconds"]
            check_time(start, end, duration)
            annotated_seconds += end - start

            if any(tag in utterance["text"] for tag in TAGS):
                excluded.append((start, end))
                excluded_count += 1
            else:
                if "<" in utterance["text"] or ">" in utterance["text"]:
                    raise ValueError(
                        f"{case_id}/{role}: unhandled annotation"
                    )
                retained_text.append(utterance["text"])

        # Merge excluded intervals so duration is not double-counted.
        merged = []
        for start, end in sorted(excluded):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        hypothesis_words = []
        excluded_words = 0
        zero_duration_words = 0

        for segment in asr["roles"][role]["segments"]:
            words = segment.get("words")
            if words is None or (segment["text"].strip() and not words):
                raise ValueError(f"{case_id}/{role}: missing word data")

            for word in words:
                start = word["start_seconds"]
                end = word["end_seconds"]
                check_time(start, end, duration)
                zero_duration_words += int(start == end)
                midpoint = (start + end) / 2

                if any(a <= midpoint < b for a, b in merged):
                    excluded_words += 1
                else:
                    hypothesis_words.append(word["text"])

        ref_text = normalize(" ".join(retained_text))
        hyp_text = normalize(" ".join(hypothesis_words))

        if not ref_text:
            raise ValueError(f"{case_id}/{role}: no retained reference words")

        score = jiwer.process_words(ref_text, hyp_text)
        reference_words = score.hits + score.substitutions + score.deletions
        excluded_seconds = sum(end - start for start, end in merged)

        row = {
            "case_id": case_id,
            "speaker": role,
            "reference_words": reference_words,
            "substitutions": score.substitutions,
            "deletions": score.deletions,
            "insertions": score.insertions,
            "wer": score.wer,
            "reference_utterances_total": len(utterances),
            "reference_utterances_excluded": excluded_count,
            "reference_annotated_seconds": annotated_seconds,
            "excluded_seconds": excluded_seconds,
            "excluded_annotated_fraction": (
                excluded_seconds / annotated_seconds
                if annotated_seconds else None
            ),
            "hypothesis_word_entries_excluded": excluded_words,
            "zero_duration_word_entries": zero_duration_words,
            "normalized_reference": ref_text,
            "normalized_hypothesis": hyp_text,
        }
        rows.append(row)

        print(
            f"{case_id} {role}: WER={score.wer:.2%}, "
            f"N={reference_words}, "
            f"excluded intervals={excluded_count}/{len(utterances)}"
        )

totals = {
    key: sum(row[key] for row in rows)
    for key in ("reference_words", "substitutions", "deletions", "insertions")
}
totals["wer"] = (
    totals["substitutions"] + totals["deletions"] + totals["insertions"]
) / totals["reference_words"]

case_scores = []
for case_id in split["pilot"]:
    selected = [row for row in rows if row["case_id"] == case_id]
    n = sum(row["reference_words"] for row in selected)
    errors = sum(
        row["substitutions"] + row["deletions"] + row["insertions"]
        for row in selected
    )
    case_scores.append({
        "case_id": case_id,
        "reference_words": n,
        "errors": errors,
        "wer": errors / n,
    })

project_commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()
dirty = bool(subprocess.check_output(
    ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
).strip())

report = {
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "project_commit": project_commit,
    "working_tree_dirty": dirty,
    "scoring_script_sha256": sha256(Path(__file__)),
    "jiwer_version": version("jiwer"),
    "policy": policy,
    "inputs": inputs,
    "overall": totals,
    "per_case": case_scores,
    "per_speaker": rows,
}

OUTPUT.mkdir(parents=True)
report_path = OUTPUT / "pilot_wer_report.json"
report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

print(f"\nOverall retained-region WER: {totals['wer']:.2%}")
print(f"Report: {report_path}")