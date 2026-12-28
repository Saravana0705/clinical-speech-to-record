import argparse
import hashlib
import json
import math

from collections import Counter
from pathlib import Path


ASR_ROOT = Path(
    "results/asr/cohere_mixed_development_v1"
)

DIAR_ROOT = Path(
    "results/asr/speaker_attribution_mixed_dev_v1"
    "/pyannote_full_v1"
)

OUTPUT = Path(
    "results/asr/cohere_pyannote_alignment_dev_v1"
)

CASES = (
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06",
)

EXPECTED_WORDS = {
    "day1_consultation07": 2659,
    "day2_consultation07": 1335,
    "day3_consultation06": 604,
}

MODES = ("exclusive", "regular")

EPSILON = 0.000001


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


def union_duration(intervals):

    if not intervals:
        return 0.0

    intervals = sorted(intervals)

    start, end = intervals[0]

    total = 0.0

    for next_start, next_end in intervals[1:]:

        if next_start <= end:

            end = max(end, next_end)

        else:

            total += end - start

            start, end = next_start, next_end

    return total + end - start


def assign_speaker(start, end, segments):

    duration = end - start

    intersections = {}

    for segment in segments:

        left = max(
            start,
            segment["start_seconds"]
        )

        right = min(
            end,
            segment["end_seconds"]
        )

        if right > left:

            speaker = segment["speaker"]

            intersections.setdefault(
                speaker, []
            ).append((left, right))

    overlaps = {
        speaker: union_duration(intervals)
        for speaker, intervals
        in intersections.items()
    }

    overlaps = {
        speaker: value
        for speaker, value in overlaps.items()
        if value > EPSILON
    }

    ranked = sorted(
        overlaps.items(),
        key=lambda item: (-item[1], item[0])
    )

    assigned = "UNKNOWN"
    reason = "no_overlap"
    winning_fraction = 0.0

    if ranked:

        winner, amount = ranked[0]

        winning_fraction = min(
            1.0,
            amount / duration
        )

        tied = (
            len(ranked) > 1
            and abs(
                ranked[0][1] - ranked[1][1]
            ) <= EPSILON
        )

        if tied:

            reason = "equal_overlap"

        else:

            assigned = winner
            reason = "maximum_overlap"

    return {
        "speaker": assigned,
        "assignment_reason": reason,
        "overlap_seconds": overlaps,
        "winning_overlap_fraction": winning_fraction,
        "multiple_speakers_overlap": len(ranked) > 1,
        "low_coverage": (
            assigned != "UNKNOWN"
            and winning_fraction < 0.5
        ),
    }


def offline_tests():

    def segment(speaker, start, end):

        return {
            "speaker": speaker,
            "start_seconds": start,
            "end_seconds": end
        }

    # Complete overlap
    result = assign_speaker(
        0, 1, [segment("A", 0, 1)]
    )

    assert result["speaker"] == "A"

    # No overlap
    result = assign_speaker(
        0, 1, [segment("A", 2, 3)]
    )

    assert result["speaker"] == "UNKNOWN"

    # Equal overlap
    result = assign_speaker(
        0, 1,
        [
            segment("A", 0, 0.5),
            segment("B", 0.5, 1)
        ]
    )

    assert result["speaker"] == "UNKNOWN"
    assert result["assignment_reason"] == "equal_overlap"

    # Unequal overlap
    result = assign_speaker(
        0, 1,
        [
            segment("A", 0, 0.75),
            segment("B", 0.75, 1)
        ]
    )

    assert result["speaker"] == "A"
    assert result["multiple_speakers_overlap"]
    assert abs(
        result["winning_overlap_fraction"] - 0.75
    ) < EPSILON

    # Low coverage
    result = assign_speaker(
        0, 1, [segment("A", 0, 0.2)]
    )

    assert result["speaker"] == "A"
    assert result["low_coverage"]

    # Same-speaker overlapping intervals must
    # not be counted twice.
    result = assign_speaker(
        0, 1,
        [
            segment("A", 0, 0.6),
            segment("A", 0.4, 1)
        ]
    )

    assert abs(
        result["overlap_seconds"]["A"] - 1
    ) < EPSILON

    print("Offline alignment fixtures: PASS")


def validate_segments(
    segments, speakers, duration, mode
):

    assert segments

    found = set()

    previous_end = None

    ordered = sorted(
        segments,
        key=lambda item: (
            item["start_seconds"],
            item["end_seconds"]
        )
    )

    for segment in ordered:

        start = segment["start_seconds"]
        end = segment["end_seconds"]
        speaker = segment["speaker"]

        assert math.isfinite(start)
        assert math.isfinite(end)
        assert 0 <= start < end
        assert end <= duration + 0.1
        assert speaker in speakers

        found.add(speaker)

        if (
            mode == "exclusive"
            and previous_end is not None
        ):

            assert start >= previous_end - EPSILON

        previous_end = end

    assert found == speakers

    return ordered


def summarize(words, mode):

    counts = Counter()

    for word in words:

        result = word["assignments"][mode]

        counts[result["speaker"]] += 1

    total = len(words)

    unknown = counts.get("UNKNOWN", 0)

    return {
        "word_count": total,
        "assigned_words": total - unknown,
        "unknown_words": unknown,
        "assignment_coverage_percent": (
            100 * (total - unknown) / total
        ),
        "speaker_counts": dict(sorted(counts.items())),
        "no_overlap_words": sum(
            word["assignments"][mode]["assignment_reason"]
            == "no_overlap"
            for word in words
        ),
        "equal_overlap_words": sum(
            word["assignments"][mode]["assignment_reason"]
            == "equal_overlap"
            for word in words
        ),
        "multiple_speakers_overlap_words": sum(
            word["assignments"][mode]["multiple_speakers_overlap"]
            for word in words
        ),
        "low_coverage_words": sum(
            word["assignments"][mode]["low_coverage"]
            for word in words
        ),
    }


def process_case(case):

    asr_path = (
        ASR_ROOT / "recordings" / case
        / "native_response.json"
    )

    diar_path = DIAR_ROOT / f"{case}.json"

    asr = read_json(asr_path)
    diar = read_json(diar_path)

    asr_summary = read_json(
        asr_path.parent / "summary.json"
    )

    assert sha256(asr_path) == (
        asr_summary["native_sha256"]
    )

    assert asr_summary["status"] == "PASS"

    assert asr["case_id"] == case
    assert diar["case_id"] == case

    assert asr["audio_sha256"] == diar["audio_sha256"]

    duration = asr["audio_duration_seconds"]

    assert abs(
        duration - diar["duration_seconds"]
    ) < 0.001

    assert asr["reserved_cases_used"] is False
    assert diar["reserved_cases_used"] is False

    assert asr["reference_transcript_used"] is False
    assert asr["ground_truth_roles_used"] is False

    assert diar["speaker_count"] == 2

    speakers = set(diar["speakers"])

    assert len(speakers) == 2
    assert "UNKNOWN" not in speakers

    assert diar["exclusive_overlaps"] == 0

    segments = {}

    for mode in MODES:

        segments[mode] = validate_segments(
            diar[f"{mode}_segments"],
            speakers,
            duration,
            mode
        )

    aligned = asr["native_timestamps"]

    assert len(aligned) == 1

    native_words = aligned[0]["chunks"]

    assert len(native_words) == EXPECTED_WORDS[case]

    words = []

    for index, word in enumerate(native_words):

        start, end = word["timestamp"]

        assert math.isfinite(start)
        assert math.isfinite(end)
        assert 0 <= start < end
        assert end <= duration + 0.1

        assignments = {
            mode: assign_speaker(
                start,
                end,
                segments[mode]
            )
            for mode in MODES
        }

        words.append({
            "word_index": index,
            "text": word["text"],
            "start_seconds": start,
            "end_seconds": end,
            "assignments": assignments
        })

    assert len(words) == len(native_words)

    agreement = sum(
        word["assignments"]["exclusive"]["speaker"]
        == word["assignments"]["regular"]["speaker"]
        for word in words
    )

    summary = {
        "case_id": case,
        "audio_seconds": duration,
        "word_count": len(words),
        "exclusive_segment_count": len(
            segments["exclusive"]
        ),
        "regular_segment_count": len(
            segments["regular"]
        ),
        "exclusive": summarize(words, "exclusive"),
        "regular": summarize(words, "regular"),
        "mode_agreement_words": agreement,
        "mode_disagreement_words": len(words) - agreement,
        "mode_agreement_percent": (
            100 * agreement / len(words)
        ),
    }

    return {
        "case_id": case,
        "asr_native_sha256": sha256(asr_path),
        "diarization_native_sha256": sha256(diar_path),
        "audio_sha256": asr["audio_sha256"],
        "asr_model": asr["model_id"],
        "asr_revision": asr["model_revision"],
        "diarization_model": diar["model_id"],
        "diarization_revision": diar["revision"],
        "primary_diarization_mode": "exclusive",
        "alignment_method": "maximum_temporal_overlap",
        "tie_tolerance_seconds": EPSILON,
        "low_coverage_threshold": 0.5,
        "reference_transcript_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "semantic_role_assignment_performed": False,
        "summary": summary,
        "words": words,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    offline_tests()

    if args.execute and OUTPUT.exists():

        raise FileExistsError(
            "Output already exists. Do not overwrite."
        )

    outputs = [
        process_case(case)
        for case in CASES
    ]

    all_words = [
        word
        for output in outputs
        for word in output["words"]
    ]

    assert len(all_words) == 4598

    summaries = [
        output["summary"]
        for output in outputs
    ]

    pooled = {}

    for mode in MODES:

        assigned = sum(
            row[mode]["assigned_words"]
            for row in summaries
        )

        pooled[mode] = {
            "word_count": len(all_words),
            "assigned_words": assigned,
            "unknown_words": len(all_words) - assigned,
            "assignment_coverage_percent": (
                100 * assigned / len(all_words)
            ),
        }

        for field in (
            "no_overlap_words",
            "equal_overlap_words",
            "multiple_speakers_overlap_words",
            "low_coverage_words"
        ):

            pooled[mode][field] = sum(
                row[mode][field]
                for row in summaries
            )

    agreement = sum(
        row["mode_agreement_words"]
        for row in summaries
    )

    overall = {
        "experiment_id": (
            "cohere_pyannote_alignment_dev_v1"
        ),
        "consultations": len(outputs),
        "total_word_count": len(all_words),
        "primary_mode": "exclusive",
        "alignment_method": "maximum_temporal_overlap",
        "pooled": pooled,
        "mode_agreement_words": agreement,
        "mode_disagreement_words": (
            len(all_words) - agreement
        ),
        "mode_agreement_percent": (
            100 * agreement / len(all_words)
        ),
        "agreement_includes_unknown_labels": True,
        "reference_transcript_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "semantic_role_assignment_performed": False,
        "recording_results": summaries,
    }

    print(json.dumps(overall, indent=2))

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("Files created: 0")
        return

    OUTPUT.mkdir(parents=True, exist_ok=False)

    for output in outputs:

        write_json(
            OUTPUT / f"{output['case_id']}.json",
            output
        )

    write_json(
        OUTPUT / "alignment_summary_v1.json",
        overall
    )

    manifest = {
        path.name: sha256(path)
        for path in sorted(OUTPUT.glob("*.json"))
    }

    write_json(
        OUTPUT / "evidence_sha256.json",
        manifest
    )

    print("\nOutput:", OUTPUT)
    print("Files created:", len(manifest) + 1)
    print("New model inference: False")
    print("API requests submitted: 0")

    print("\nCOHERE PYANNOTE SPEAKER ALIGNMENT: PASS")


if __name__ == "__main__":

    main()
