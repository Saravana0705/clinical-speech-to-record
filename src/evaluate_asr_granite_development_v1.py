import sys
import re
import json
import math
import hashlib
from pathlib import Path
from importlib.metadata import version

import jiwer

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

SCORER_PATH = ROOT / "src/evaluate_asr_development.py"

EXPECTED_SCORER_HASH = (
    "ee7a0dab90a097b6889defd74baea49a9"
    "b4c07d819d642e65151b78d361c4b22"
)

assert hashlib.sha256(
    SCORER_PATH.read_bytes().replace(b"\r\n", b"\n")
).hexdigest() == EXPECTED_SCORER_HASH

import evaluate_asr_development as scorer

assert version("jiwer") == "4.0.0"

EXPERIMENT_ID = (
    "granite_turboctc_cpu_fp32_chunked_ctc_words_dev_v1"
)

CASES = [
    "day1_consultation07",
    "day1_consultation08",
    "day1_consultation09",
    "day2_consultation07",
    "day2_consultation08",
    "day3_consultation04",
    "day3_consultation06",
    "day4_consultation02",
    "day4_consultation04",
    "day5_consultation02",
    "day5_consultation06",
    "day5_consultation08"
]

ROLES = ["doctor", "patient"]

ASR_ROOT = ROOT / "results/asr"

GRANITE_ROOT = (
    ASR_ROOT / "granite_turboctc_development_execution_v1"
)

COMMON_ROOT = GRANITE_ROOT / "development/common"

BASELINE_ROOT = ASR_ROOT / "small_en_cpu_int8_words_v2"

REFERENCE_ROOT = ROOT / "data/processed/primock57"

OUTPUT = (
    ROOT / "results/evaluation/"
    "granite_turboctc_development_v1"
)

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def add_cer(row):

    ref = "".join(
        row["normalized_reference"].split()
    )

    hyp = "".join(
        row["normalized_hypothesis"].split()
    )

    result = jiwer.process_characters(ref, hyp)

    return {
        **row,
        "reference_characters": (
            result.hits
            + result.substitutions
            + result.deletions
        ),
        "character_substitutions": result.substitutions,
        "character_deletions": result.deletions,
        "character_insertions": result.insertions,
        "cer": result.cer
    }

def clean_reference(text):

    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:

        text = text.replace(marker, " ")

    assert not re.findall(r"<[^>]+>", text)

    return text

def normalize(text):

    return scorer.canonicalize(
        scorer.normalize(text)
    )

def score_full(case, role, reference, asr):

    ref_text = " ".join(
        clean_reference(u["text"])
        for u in reference["utterances"]
        if u["speaker"] == role
    )

    hyp_text = " ".join(
        word["text"]
        for segment in asr["roles"][role]["segments"]
        for word in segment["words"]
    )

    ref = normalize(ref_text)
    hyp = normalize(hyp_text)

    assert ref.strip()

    result = jiwer.process_words(ref, hyp)

    row = {
        "case_id": case,
        "speaker": role,
        "reference_words": (
            result.hits
            + result.substitutions
            + result.deletions
        ),
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "wer": result.wer,
        "normalized_reference": ref,
        "normalized_hypothesis": hyp,
        "hypothesis_word_entries_excluded": 0
    }

    return add_cer(row)

def pool(rows):

    fields = [
        "reference_words",
        "substitutions",
        "deletions",
        "insertions",
        "reference_characters",
        "character_substitutions",
        "character_deletions",
        "character_insertions",
        "hypothesis_word_entries_excluded"
    ]

    result = {
        field: sum(row[field] for row in rows)
        for field in fields
    }

    result["word_errors"] = (
        result["substitutions"]
        + result["deletions"]
        + result["insertions"]
    )

    result["character_errors"] = (
        result["character_substitutions"]
        + result["character_deletions"]
        + result["character_insertions"]
    )

    result["wer"] = (
        result["word_errors"]
        / result["reference_words"]
    )

    result["cer"] = (
        result["character_errors"]
        / result["reference_characters"]
    )

    return result

historical = read_json(
    ROOT / "results/evaluation/"
    "asr_development_clear_intervals_spelling_v2/"
    "development_wer_report.json"
)

historical_inputs = {
    row["case_id"]: row
    for row in historical["inputs"]
}

historical_scores = {
    (row["case_id"], row["speaker"]): row
    for row in historical["per_speaker"]
}

manifest = read_json(
    GRANITE_ROOT / "granite_execution_manifest_v1.json"
)

assert manifest["experiment_id"] == EXPERIMENT_ID
assert manifest["reserved_evaluation_cases_used"] is False
assert set(historical_inputs) == set(CASES)

assert {
    path.parent.name
    for path in COMMON_ROOT.glob("*/asr_transcript.json")
} == set(CASES)

print("Common scorer SHA256: PASS")
print("jiwer version:", version("jiwer"))
print("Development case coverage: PASS")

results = {
    "primary_baseline": [],
    "primary_granite": [],
    "full_baseline": [],
    "full_granite": []
}

inputs = []

for case in CASES:

    matches = [
        path
        for subset in ["pilot", "development"]
        for path in (REFERENCE_ROOT / subset).rglob(
            f"{case}_reference_transcript.json"
        )
    ]

    assert len(matches) == 1, case

    reference_path = matches[0]

    baseline_path = (
        BASELINE_ROOT / case / "asr_transcript.json"
    )

    granite_path = (
        COMMON_ROOT / case / "asr_transcript.json"
    )

    expected = historical_inputs[case]

    assert sha256(reference_path) == (
        expected["reference_sha256"]
    ), case

    assert sha256(baseline_path) == (
        expected["asr_sha256"]
    ), case

    relative = granite_path.relative_to(
        GRANITE_ROOT
    ).as_posix()

    assert sha256(granite_path) == (
        manifest["files"][relative]["sha256"]
    ), case

    reference = read_json(reference_path)
    baseline = read_json(baseline_path)
    granite = read_json(granite_path)

    assert reference["case_id"] == case
    assert baseline["case_id"] == case
    assert granite["case_id"] == case
    assert granite["experiment_id"] == EXPERIMENT_ID

    assert set(granite["roles"]) == set(ROLES)

    inputs.append({
        "case_id": case,
        "reference_sha256": sha256(reference_path),
        "baseline_sha256": sha256(baseline_path),
        "granite_sha256": sha256(granite_path)
    })

    for role in ROLES:

        assert baseline["roles"][role]["audio_sha256"] == (
            granite["roles"][role]["audio_sha256"]
        ), (case, role)

        assert math.isclose(
            baseline["roles"][role]["audio_duration_seconds"],
            granite["roles"][role]["audio_duration_seconds"],
            abs_tol=0.000001
        )

        primary_baseline = add_cer(
            scorer.score_speaker(
                case, role, reference, baseline
            )
        )

        primary_granite = add_cer(
            scorer.score_speaker(
                case, role, reference, granite
            )
        )

        old = historical_scores[(case, role)]

        for field in [
            "reference_words",
            "substitutions",
            "deletions",
            "insertions",
            "hypothesis_word_entries_excluded"
        ]:

            assert primary_baseline[field] == old[field], (
                case, role, field
            )

        assert primary_baseline["normalized_reference"] == (
            primary_granite["normalized_reference"]
        )

        full_baseline = score_full(
            case, role, reference, baseline
        )

        full_granite = score_full(
            case, role, reference, granite
        )

        assert full_baseline["normalized_reference"] == (
            full_granite["normalized_reference"]
        )

        results["primary_baseline"].append(
            primary_baseline
        )

        results["primary_granite"].append(
            primary_granite
        )

        results["full_baseline"].append(
            full_baseline
        )

        results["full_granite"].append(
            full_granite
        )

        print(
            case, role,
            "| Primary WER:",
            round(primary_granite["wer"] * 100, 2),
            "| Full WER:",
            round(full_granite["wer"] * 100, 2)
        )

assert all(
    len(rows) == 24
    for rows in results.values()
)

summary = {
    name: pool(rows)
    for name, rows in results.items()
}

pb = summary["primary_baseline"]
pg = summary["primary_granite"]

fb = summary["full_baseline"]
fg = summary["full_granite"]

# Historical primary baseline regression

assert pb["reference_words"] == pg["reference_words"] == 9893

assert (
    pb["reference_characters"]
    == pg["reference_characters"]
    == 38874
)

assert pb["word_errors"] == 1297
assert pb["character_errors"] == 3421

# Historical supplementary baseline regression

assert fb["reference_words"] == fg["reference_words"] == 16446

assert (
    fb["reference_characters"]
    == fg["reference_characters"]
    == 64522
)

assert fb["word_errors"] == 2668

assert math.isclose(
    fb["cer"] * 100,
    11.29382,
    abs_tol=0.0001
)

speaker_summary = {
    name: {
        role: pool([
            row
            for row in rows
            if row["speaker"] == role
        ])
        for role in ROLES
    }
    for name, rows in results.items()
}

# Avoid duplicating clinical transcript text
# in the saved scoring report.

recording_results = {
    name: [
        {
            key: value
            for key, value in row.items()
            if key not in [
                "normalized_reference",
                "normalized_hypothesis"
            ]
        }
        for row in rows
    ]
    for name, rows in results.items()
}

report = {
    "experiment_id": EXPERIMENT_ID,
    "development_cases": CASES,
    "recordings": 24,
    "reserved_evaluation_cases_used": False,
    "jiwer_version": version("jiwer"),
    "scorer_sha256": EXPECTED_SCORER_HASH,
    "aggregation": "pooled_edit_counts",
    "cer_policy": "whitespace_removed",
    "original_transcripts_modified": False,
    "inputs": inputs,
    "summary": summary,
    "speaker_summary": speaker_summary,
    "per_recording": recording_results
}

OUTPUT.mkdir(parents=True, exist_ok=True)

report_path = OUTPUT / "granite_development_scores_v1.json"

with report_path.open("x", encoding="utf-8") as file:

    json.dump(report, file, indent=2)

print("\nHistorical baseline regression: 24/24 PASS")
print("Reference SHA256 verification: PASS")
print("Baseline SHA256 verification: PASS")
print("Granite SHA256 verification: PASS")
print("Audio identity verification: PASS")

print("\nPOOLED BENCHMARK RESULTS")

for name, row in summary.items():

    print(
        name,
        "| WER:", round(row["wer"] * 100, 4),
        "| CER:", round(row["cer"] * 100, 4)
    )

print("\nSPEAKER-SPECIFIC RESULTS")

for name, roles in speaker_summary.items():

    for role, row in roles.items():

        print(
            name, role,
            "| WER:", round(row["wer"] * 100, 4),
            "| CER:", round(row["cer"] * 100, 4)
        )

print("\nReport:", report_path)
print("\nGRANITE DEVELOPMENT SCORING: PASS")