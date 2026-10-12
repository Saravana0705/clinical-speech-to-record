from pathlib import Path
import hashlib
import json

import jiwer

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/evaluation/asr_clear_intervals_v1/pilot_wer_report.json"
OUTPUT = REPORT.parent / "pilot_error_review.json"

if OUTPUT.exists():
    raise SystemExit(f"Review file already exists: {OUTPUT}")

report = json.loads(REPORT.read_text(encoding="utf-8"))
errors = []

for row in report["per_speaker"]:
    result = jiwer.process_words(
        row["normalized_reference"],
        row["normalized_hypothesis"],
    )
    reference = result.references[0]
    hypothesis = result.hypotheses[0]

    for chunk in result.alignments[0]:
        if chunk.type == "equal":
            continue

        ref_start = chunk.ref_start_idx
        ref_end = chunk.ref_end_idx
        hyp_start = chunk.hyp_start_idx
        hyp_end = chunk.hyp_end_idx

        errors.append({
            "error_id": f"error_{len(errors) + 1:04d}",
            "case_id": row["case_id"],
            "speaker": row["speaker"],
            "alignment_type": chunk.type,
            "reference": " ".join(reference[ref_start:ref_end]),
            "hypothesis": " ".join(hypothesis[hyp_start:hyp_end]),
            "reference_context": " ".join(
                reference[max(0, ref_start - 6):ref_end + 6]
            ),
            "hypothesis_context": " ".join(
                hypothesis[max(0, hyp_start - 6):hyp_end + 6]
            ),
            "review_category": "unreviewed",
            "audio_checked": False,
            "review_notes": "",
        })

output = {
    "source_report_sha256": hashlib.sha256(REPORT.read_bytes()).hexdigest(),
    "policy_id": report["policy"]["policy_id"],
    "description": (
        "Alignment error groups from retained normalized text. "
        "Groups can contain multiple words and are not timestamped."
    ),
    "errors": errors,
}

OUTPUT.write_text(
    json.dumps(output, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

print(f"Error groups: {len(errors)}")
print(f"Review file: {OUTPUT}")