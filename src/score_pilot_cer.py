"""Score CER from the frozen spelling-v2 pilot WER report."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from math import isclose
from pathlib import Path

import jiwer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = (
    ROOT / "results/evaluation/asr_clear_intervals_spelling_v2/pilot_wer_report.json"
)
POLICY_ID = "clear_intervals_spelling_v2"
WORD_COUNTS = ("reference_words", "substitutions", "deletions", "insertions")
CHARACTER_COUNTS = (
    "reference_characters",
    "character_substitutions",
    "character_deletions",
    "character_insertions",
)


def score_speaker(row):
    reference = row["normalized_reference"]
    hypothesis = row["normalized_hypothesis"]
    word = jiwer.process_words(reference, hypothesis)
    counts = (
        word.hits + word.substitutions + word.deletions,
        word.substitutions,
        word.deletions,
        word.insertions,
    )
    expected = tuple(row[key] for key in WORD_COUNTS)
    if counts != expected:
        raise ValueError(
            f"{row['case_id']}/{row['speaker']}: "
            f"recomputed word counts {counts} differ from saved counts {expected}"
        )

    reference_chars = "".join(reference.split())
    hypothesis_chars = "".join(hypothesis.split())
    if not reference_chars:
        raise ValueError(f"{row['case_id']}/{row['speaker']}: empty reference text")
    char = jiwer.process_characters(reference_chars, hypothesis_chars)
    return {
        "case_id": row["case_id"],
        "speaker": row["speaker"],
        **dict(zip(WORD_COUNTS, counts)),
        "reference_characters": len(reference_chars),
        "character_substitutions": char.substitutions,
        "character_deletions": char.deletions,
        "character_insertions": char.insertions,
    }


def aggregate(rows):
    counts = {
        key: sum(row[key] for row in rows) for key in WORD_COUNTS + CHARACTER_COUNTS
    }
    if not counts["reference_words"] or not counts["reference_characters"]:
        raise ValueError("Scoring group has no reference text")
    counts["word_errors"] = sum(counts[key] for key in WORD_COUNTS[1:])
    counts["character_errors"] = sum(counts[key] for key in CHARACTER_COUNTS[1:])
    counts["wer"] = counts["word_errors"] / counts["reference_words"]
    counts["cer"] = counts["character_errors"] / counts["reference_characters"]
    return counts


def score_report(report):
    if report["policy"]["policy_id"] != POLICY_ID:
        raise ValueError(f"Expected scoring policy {POLICY_ID}")
    speakers = [score_speaker(row) for row in report["per_speaker"]]
    keys = [(row["case_id"], row["speaker"]) for row in speakers]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate case/speaker pair in the source report")

    overall = aggregate(speakers)
    original = report["overall"]
    if any(overall[key] != original[key] for key in WORD_COUNTS) or not isclose(
        overall["wer"], original["wer"]
    ):
        raise ValueError("Recomputed pooled WER differs from the saved report")

    case_ids = [row["case_id"] for row in report["per_case"]]
    if len(case_ids) != len(set(case_ids)) or set(case_ids) != {
        row["case_id"] for row in speakers
    }:
        raise ValueError("Source report case and speaker inventories disagree")

    cases = []
    for old_case in report["per_case"]:
        case_id = old_case["case_id"]
        scores = aggregate([row for row in speakers if row["case_id"] == case_id])
        if (scores["reference_words"], scores["word_errors"]) != (
            old_case["reference_words"], old_case["errors"]
        ):
            raise ValueError(f"{case_id}: recomputed word counts differ from the report")
        cases.append({"case_id": case_id, **scores})

    return {
        "overall": overall,
        "per_case": cases,
        "per_speaker": [{**row, **aggregate([row])} for row in speakers],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, help="New JSON report path")
    args = parser.parse_args()
    output = args.output or args.report.with_name("pilot_cer_report.json")
    try:
        source = args.report.read_bytes()
        original = json.loads(source)
        scores = score_report(original)
        result = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_report": args.report.name,
            "source_report_sha256": hashlib.sha256(source).hexdigest(),
            "scoring_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "jiwer_version": version("jiwer"),
            "source_jiwer_version": original["jiwer_version"],
            "source_policy": original["policy"],
            "cer_policy": {
                "text": "Saved spelling-v2 normalized reference and hypothesis",
                "whitespace": "Remove all whitespace before scoring. Keep other characters.",
                "alignment": "Align separately for each case and speaker.",
                "aggregation": "Sum character edits and reference characters before division.",
            },
            "inputs": original["inputs"],
            **scores,
        }
        content = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        with output.open("x", encoding="utf-8") as handle:
            handle.write(content)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Scoring failed: {exc}\n")

    for row in [*scores["per_case"], scores["overall"]]:
        name = row.get("case_id", "Overall")
        print(
            f"{name}: WER {row['wer']:.2%} "
            f"({row['word_errors']}/{row['reference_words']}), "
            f"CER {row['cer']:.2%} "
            f"({row['character_errors']}/{row['reference_characters']})"
        )
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
