from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Prepare reference and ASR SOAP inputs.")
parser.add_argument("--case-id", default="day1_consultation08")
parser.add_argument("--asr-experiment-id", default="small_en_cpu_int8_words_v2")
parser.add_argument("--run-id", help="Suffix for a separate SOAP input directory.")
args = parser.parse_args()
if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", args.asr_experiment_id):
    parser.error("Invalid --asr-experiment-id. Use lowercase letters, digits, _ or -.")
if args.run_id is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", args.run_id):
    parser.error("Invalid --run-id. Use 1–48 lowercase letters, digits, _ or -.")
CASE_ID = args.case_id
GAP_SECONDS = 1.5

SPLIT_PATH = ROOT / "configs/primock57_split_v1.json"
REFERENCE_PATH = (
    ROOT / "data/processed/primock57/pilot"
    / f"{CASE_ID}_reference_transcript.json"
)
ASR_PATH = (
    ROOT / "results/asr" / args.asr_experiment_id
    / CASE_ID / "asr_transcript.json"
)
input_experiment = "soap_inputs_v1"
if args.run_id:
    input_experiment = f"{input_experiment}_{args.run_id}"
OUTPUT = ROOT / "data/processed" / input_experiment / CASE_ID

if OUTPUT.exists():
    raise SystemExit(f"Preserve existing inputs before rerunning: {OUTPUT}")

split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
if CASE_ID not in split["pilot"]:
    raise ValueError("Only configured pilot cases are allowed")

reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
asr = json.loads(ASR_PATH.read_text(encoding="utf-8"))

for record in (reference, asr):
    if record["case_id"] != CASE_ID:
        raise ValueError("Case ID mismatch")
    if record["dataset_commit"] != split["dataset_commit"]:
        raise ValueError("Dataset version mismatch")

reference_units = [
    {
        "unit_id": u["utterance_id"],
        "speaker": u["speaker"],
        "start_seconds": u["start_seconds"],
        "end_seconds": u["end_seconds"],
        "text": u["text"],
        "source_ids": [u["utterance_id"]],
    }
    for u in reference["utterances"]
]

words = []
for role in ("doctor", "patient"):
    for segment in asr["roles"][role]["segments"]:
        if segment["text"].strip() and not segment.get("words"):
            raise ValueError("Missing ASR word timestamps")
        for index, word in enumerate(segment["words"], start=1):
            words.append({
                "word_id": f"{segment['segment_id']}_word_{index:04d}",
                "speaker": role,
                **word,
            })

words.sort(key=lambda w: (
    w["start_seconds"], w["end_seconds"], w["speaker"], w["word_id"]
))

if len({w["word_id"] for w in words}) != len(words):
    raise ValueError("Duplicate ASR word IDs")

# Approximate turns from estimated word times.
# Start a new group on speaker change or a gap exceeding 1.5 seconds.
asr_units = []
for word in words:
    new_group = (
        not asr_units
        or word["speaker"] != asr_units[-1]["speaker"]
        or word["start_seconds"] - asr_units[-1]["end_seconds"]
        > GAP_SECONDS
    )

    if new_group:
        asr_units.append({
            "unit_id": f"{CASE_ID}_asr_turn_{len(asr_units) + 1:04d}",
            "speaker": word["speaker"],
            "start_seconds": word["start_seconds"],
            "end_seconds": word["end_seconds"],
            "text": word["text"],
            "source_ids": [word["word_id"]],
        })
    else:
        unit = asr_units[-1]
        unit["end_seconds"] = max(
            unit["end_seconds"], word["end_seconds"]
        )
        unit["text"] += word["text"]
        unit["source_ids"].append(word["word_id"])

if sum(len(u["source_ids"]) for u in asr_units) != len(words):
    raise ValueError("ASR word preservation check failed")

commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()

OUTPUT.mkdir(parents=True)

for condition, source_path, units in (
    ("reference", REFERENCE_PATH, reference_units),
    ("asr", ASR_PATH, asr_units),
):
    bundle = {
        "case_id": CASE_ID,
        "condition": condition,
        "dataset_commit": split["dataset_commit"],
        "preparation_project_commit": commit,
        "preparation_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "source_path": source_path.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "grouping": (
            "Original reference utterances"
            if condition == "reference"
            else "Estimated word-time groups; speaker change or gap > 1.5 s"
        ),
        "units": units,
    }

    (OUTPUT / f"{condition}_input.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / f"{condition}_input.txt").write_text(
        "\n".join(
            f"[{u['unit_id']}] "
            f"[{u['start_seconds']:.3f}-{u['end_seconds']:.3f}] "
            f"{u['speaker'].upper()}: {u['text'].strip()}"
            for u in units
        ) + "\n",
        encoding="utf-8",
    )
    print(f"{condition}: {len(units)} input units")

print(f"ASR word entries preserved: {len(words)}")
print(f"Outputs: {OUTPUT}")