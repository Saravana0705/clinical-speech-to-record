import argparse
import hashlib
import json
import re

from collections import Counter
from pathlib import Path


INPUT = Path(
    "results/asr/cohere_pyannote_alignment_dev_v1"
)

OUTPUT = Path(
    "results/asr/cohere_pyannote_role_attribution_dev_v1"
)

CASES = (
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06",
)

GAP_SECONDS = 1.5

MIN_CUE_TURNS = 3

MIN_SCORE_MARGIN = 0.05

MODES = ("exclusive", "regular")


DOCTOR_CUES = {
    "clinical_questions": (
        r"\b(?:do you|did you|have you|are you|"
        r"can you|could you|would you)\b"
    ),
    "history_questions": (
        r"\b(?:how long|when did|"
        r"what brings you|tell me about|"
        r"where does it hurt)\b"
    ),
    "examination": (
        r"\b(?:examine you|have a look|"
        r"check your|listen to your)\b"
    ),
    "treatment_guidance": (
        r"\b(?:i recommend|i would recommend|"
        r"i will prescribe|i'll prescribe|"
        r"i suggest|you should take|"
        r"i would like you to)\b"
    ),
}

PATIENT_CUES = {
    "personal_symptoms": (
        r"\b(?:i feel|i felt|i noticed|"
        r"i've noticed|i have noticed|"
        r"it hurts|my pain|my symptoms)\b"
    ),
    "personal_history": (
        r"\b(?:i've been|i have been|"
        r"i've had|i have had|"
        r"i started feeling)\b"
    ),
    "personal_medication": (
        r"\b(?:i take|i'm taking|i am taking|"
        r"i've been taking|i have been taking|"
        r"i stopped taking)\b"
    ),
    "personal_concerns": (
        r"\b(?:i'm worried|i am worried|"
        r"i'm concerned|i am concerned|"
        r"i'm struggling|i am struggling)\b"
    ),
}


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


def normalize(text):

    text = text.lower()

    text = text.replace("\u2019", "'")

    text = re.sub(
        r"[^a-z0-9'\s]",
        " ",
        text
    )

    return " ".join(text.split())


def find_cues(text, patterns):

    normalized = normalize(text)

    return [
        name
        for name, pattern in patterns.items()
        if re.search(pattern, normalized)
    ]


def build_turns(words):

    turns = []

    current = None

    for word in words:

        speaker = word["assignments"]["exclusive"]["speaker"]

        start = word["start_seconds"]
        end = word["end_seconds"]

        if speaker == "UNKNOWN":

            if current is not None:

                turns.append(current)
                current = None

            continue

        new_turn = (
            current is None
            or current["speaker"] != speaker
            or start - current["end_seconds"] > GAP_SECONDS
        )

        if new_turn:

            if current is not None:

                turns.append(current)

            current = {
                "speaker": speaker,
                "start_seconds": start,
                "end_seconds": end,
                "words": [word["text"]],
            }

        else:

            current["words"].append(word["text"])

            current["end_seconds"] = end

    if current is not None:

        turns.append(current)

    for turn in turns:

        turn["text"] = " ".join(turn.pop("words"))

    return turns


def score_turns(turns, speaker):

    selected = [
        turn
        for turn in turns
        if turn["speaker"] == speaker
    ]

    assert selected

    doctor_turns = 0
    patient_turns = 0
    cue_turns = 0

    doctor_categories = Counter()
    patient_categories = Counter()

    for turn in selected:

        doctor = find_cues(
            turn["text"],
            DOCTOR_CUES
        )

        patient = find_cues(
            turn["text"],
            PATIENT_CUES
        )

        doctor_categories.update(doctor)
        patient_categories.update(patient)

        doctor_turns += bool(doctor)
        patient_turns += bool(patient)
        cue_turns += bool(doctor or patient)

    total = len(selected)

    return {
        "turn_count": total,
        "cue_bearing_turns": cue_turns,
        "doctor_cue_turns": doctor_turns,
        "patient_cue_turns": patient_turns,
        "doctor_cue_rate": doctor_turns / total,
        "patient_cue_rate": patient_turns / total,
        "role_affinity": (
            doctor_turns - patient_turns
        ) / total,
        "doctor_cue_categories": dict(doctor_categories),
        "patient_cue_categories": dict(patient_categories),
    }


def identify_roles(scores):

    assert len(scores) == 2

    speakers = sorted(
        scores,
        key=lambda speaker: (
            -scores[speaker]["role_affinity"],
            speaker
        )
    )

    first, second = speakers

    margin = abs(
        scores[first]["role_affinity"]
        - scores[second]["role_affinity"]
    )

    total_cues = sum(
        item["cue_bearing_turns"]
        for item in scores.values()
    )

    sufficient = (
        total_cues >= MIN_CUE_TURNS
        and all(
            item["cue_bearing_turns"] >= 1
            for item in scores.values()
        )
        and margin >= MIN_SCORE_MARGIN
    )

    if sufficient:

        mapping = {
            first: "doctor",
            second: "patient",
        }

        status = "ASSIGNED"

    else:

        mapping = {
            first: "UNKNOWN",
            second: "UNKNOWN",
        }

        status = "ABSTAINED"

    mapping["UNKNOWN"] = "UNKNOWN"

    return mapping, margin, status


def offline_tests():

    assert find_cues(
        "Have you experienced any pain?",
        DOCTOR_CUES
    )

    assert find_cues(
        "I've had this pain for two days.",
        PATIENT_CUES
    )

    scores = {
        "A": {
            "role_affinity": 0.4,
            "cue_bearing_turns": 4
        },
        "B": {
            "role_affinity": -0.3,
            "cue_bearing_turns": 3
        }
    }

    mapping, margin, status = identify_roles(scores)

    assert mapping["A"] == "doctor"
    assert mapping["B"] == "patient"
    assert status == "ASSIGNED"

    scores["A"]["role_affinity"] = -0.3

    mapping, margin, status = identify_roles(scores)

    assert status == "ABSTAINED"
    assert mapping["A"] == "UNKNOWN"
    assert mapping["B"] == "UNKNOWN"

    print("Offline role identification fixtures: PASS")


def process_case(case):

    input_path = INPUT / f"{case}.json"

    source = read_json(input_path)

    assert source["case_id"] == case

    assert source["reference_transcript_used"] is False
    assert source["ground_truth_roles_used"] is False
    assert source["reserved_cases_used"] is False

    words = source["words"]

    speakers = sorted({
        word["assignments"]["exclusive"]["speaker"]
        for word in words
        if word["assignments"]["exclusive"]["speaker"]
        != "UNKNOWN"
    })

    assert len(speakers) == 2

    regular_speakers = {
        word["assignments"]["regular"]["speaker"]
        for word in words
        if word["assignments"]["regular"]["speaker"]
        != "UNKNOWN"
    }

    assert regular_speakers == set(speakers)

    turns = build_turns(words)

    scores = {
        speaker: score_turns(turns, speaker)
        for speaker in speakers
    }

    mapping, margin, status = identify_roles(scores)

    output_words = []

    for word in words:

        roles = {
            mode: mapping[
                word["assignments"][mode]["speaker"]
            ]
            for mode in MODES
        }

        output_words.append({
            **word,
            "predicted_roles": roles,
        })

    assert len(output_words) == len(words)

    counts = {}

    for mode in MODES:

        counts[mode] = dict(Counter(
            word["predicted_roles"][mode]
            for word in output_words
        ))

    summary = {
        "case_id": case,
        "word_count": len(output_words),
        "predicted_speaker_turns": len(turns),
        "role_mapping": mapping,
        "speaker_scores": scores,
        "score_margin": margin,
        "role_mapping_status": status,
        "predicted_role_counts": counts,
    }

    return {
        "case_id": case,
        "alignment_evidence_sha256": sha256(
            input_path
        ),
        "audio_sha256": source["audio_sha256"],
        "method": "rule_based_semantic_role_identification",
        "role_mapping_source_mode": "exclusive",
        "same_mapping_applied_to_regular": True,
        "gap_seconds": GAP_SECONDS,
        "minimum_cue_turns": MIN_CUE_TURNS,
        "minimum_score_margin": MIN_SCORE_MARGIN,
        "reference_transcript_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "summary": summary,
        "words": output_words,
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

    manifest = read_json(
        INPUT / "evidence_sha256.json"
    )

    for name, expected in manifest.items():

        assert sha256(INPUT / name) == expected

    outputs = [
        process_case(case)
        for case in CASES
    ]

    total = sum(
        len(output["words"])
        for output in outputs
    )

    assert total == 4598

    summaries = [
        output["summary"]
        for output in outputs
    ]

    pooled = {}

    for mode in MODES:

        counts = Counter()

        for row in summaries:

            counts.update(
                row["predicted_role_counts"][mode]
            )

        assert sum(counts.values()) == total

        known = (
            counts["doctor"] + counts["patient"]
        )

        pooled[mode] = {
            "word_count": total,
            "doctor_words": counts["doctor"],
            "patient_words": counts["patient"],
            "unknown_words": counts["UNKNOWN"],
            "semantic_role_coverage_percent": (
                100 * known / total
            ),
        }

    overall = {
        "experiment_id": (
            "cohere_pyannote_role_attribution_dev_v1"
        ),
        "method": "rule_based_semantic_role_identification",
        "consultations": len(outputs),
        "total_word_count": total,
        "role_mapped_consultations": sum(
            row["role_mapping_status"] == "ASSIGNED"
            for row in summaries
        ),
        "abstained_consultations": sum(
            row["role_mapping_status"] == "ABSTAINED"
            for row in summaries
        ),
        "gap_seconds": GAP_SECONDS,
        "minimum_cue_turns": MIN_CUE_TURNS,
        "minimum_score_margin": MIN_SCORE_MARGIN,
        "pooled": pooled,
        "reference_transcript_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "recording_results": summaries,
    }

    print(json.dumps(overall, indent=2))

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("Files created: 0")
        return

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    for output in outputs:

        write_json(
            OUTPUT / f"{output['case_id']}.json",
            output
        )

    write_json(
        OUTPUT / "role_attribution_summary_v1.json",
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

    print("\nAUTOMATIC SPEAKER ROLE IDENTIFICATION: COMPLETE")


if __name__ == "__main__":

    main()
