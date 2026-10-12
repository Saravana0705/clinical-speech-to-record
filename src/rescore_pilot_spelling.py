from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import subprocess

import jiwer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/evaluation/asr_clear_intervals_v1/pilot_wer_report.json"
OUTPUT = ROOT / "results/evaluation/asr_clear_intervals_spelling_v2"

if OUTPUT.exists():
    raise SystemExit(f"Preserve existing results before rerunning: {OUTPUT}")

original = json.loads(SOURCE.read_text(encoding="utf-8"))

if original["policy"]["policy_id"] != "clear_intervals_v1":
    raise ValueError("Unexpected source scoring policy")


def canonicalize(text):
    words = []
    for token in text.split():
        if token == "ok":
            words.append("okay")
        elif token == "alright":
            words.extend(["all", "right"])
        else:
            words.append(token)
    return " ".join(words)


# Small checks for the new rules and preservation of other content.
assert canonicalize("ok alright") == "okay all right"
assert canonicalize("no allergy to aspirin 50 mg") == (
    "no allergy to aspirin 50 mg"
)

rows = []

for old in original["per_speaker"]:
    reference = canonicalize(old["normalized_reference"])
    hypothesis = canonicalize(old["normalized_hypothesis"])
    score = jiwer.process_words(reference, hypothesis)

    row = dict(old)
    row.update({
        "previous_wer": old["wer"],
        "previous_reference_words": old["reference_words"],
        "reference_words": (
            score.hits + score.substitutions + score.deletions
        ),
        "substitutions": score.substitutions,
        "deletions": score.deletions,
        "insertions": score.insertions,
        "wer": score.wer,
        "normalized_reference": reference,
        "normalized_hypothesis": hypothesis,
    })
    rows.append(row)

case_scores = []
for old_case in original["per_case"]:
    case_id = old_case["case_id"]
    selected = [row for row in rows if row["case_id"] == case_id]
    n = sum(row["reference_words"] for row in selected)
    errors = sum(
        row["substitutions"] + row["deletions"] + row["insertions"]
        for row in selected
    )
    wer = errors / n

    case_scores.append({
        "case_id": case_id,
        "reference_words": n,
        "errors": errors,
        "previous_wer": old_case["wer"],
        "wer": wer,
        "change_percentage_points": 100 * (wer - old_case["wer"]),
    })

    print(
        f"{case_id}: {old_case['wer']:.2%} -> {wer:.2%}"
    )

totals = {
    key: sum(row[key] for row in rows)
    for key in ("reference_words", "substitutions", "deletions", "insertions")
}
totals["wer"] = (
    totals["substitutions"] + totals["deletions"] + totals["insertions"]
) / totals["reference_words"]

policy = dict(original["policy"])
policy.update({
    "policy_id": "clear_intervals_spelling_v2",
    "status": "provisional_day1_timing_spotcheck_reported",
    "additional_normalization": {
        "ok": "okay",
        "alright": "all right",
    },
    "exclusions": "Identical retained input texts to clear_intervals_v1",
    "numbers": "Unchanged from V1",
    "fillers": "Retained",
})

commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()
dirty = bool(subprocess.check_output(
    ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
).strip())

report = {
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "project_commit": commit,
    "working_tree_dirty": dirty,
    "scoring_script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "source_report_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "jiwer_version": version("jiwer"),
    "policy": policy,
    "inputs": original["inputs"],
    "previous_overall_wer": original["overall"]["wer"],
    "overall": totals,
    "per_case": case_scores,
    "per_speaker": rows,
}

OUTPUT.mkdir(parents=True)
path = OUTPUT / "pilot_wer_report.json"
path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

print(
    f"\nOverall: {original['overall']['wer']:.2%} "
    f"-> {totals['wer']:.2%}"
)
print(f"Report: {path}")