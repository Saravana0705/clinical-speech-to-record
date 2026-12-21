import csv
import json
import re
import sys
import hashlib
import jiwer

from pathlib import Path
from importlib.metadata import version

sys.path.insert(0, str(Path("src").resolve()))

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path,
    normalize,
    canonicalize
)

assert version("jiwer") == "4.0.0"

root = Path(".")

output = Path(
    "results/evaluation/"
    "asr_open_model_comparison_v4"
)

models = {
    "B0_Whisper_small_en":
        "small_en_cpu_int8_words_v2",

    "O1_Whisper_large_v3":
        "large_v3_gpu_fp16_words_dev_v1/large-v3",

    "O2_Parakeet":
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",

    "O3_Qwen3_ASR_1_7B":
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2",
    "O18_Cohere_Transcribe_2":
        "cohere_development_evidence_v1/scoring_v1/common/cohere_transcribe_2_gpu_fp16_words_dev_v1",
    "O19_Cohere_Nano":
        "cohere_development_evidence_v1/scoring_v1/common/cohere_transcribe_2_nano_gpu_fp16_words_dev_v1",
    "MedASR": "medasr_development_evidence_v1/development/common",
    "TranscribePsy2_0_6B": "transcribepsy2_development_evidence_v1/common"
}

primary_wer = {
    "B0_Whisper_small_en": 13.110279995956736,
    "O1_Whisper_large_v3": 12.665521075507935,
    "O2_Parakeet": 12.958657636712828,
    "O3_Qwen3_ASR_1_7B": 11.179621954917618,
    "O18_Cohere_Transcribe_2": 100 * 492 / 9893,
    "O19_Cohere_Nano": 100 * 662 / 9893,
    "MedASR": 100 * 4687 / 9893,
    "TranscribePsy2_0_6B": 100 * 637 / 9893
}

primary_cer = {
    "B0_Whisper_small_en": 8.800226372382569,
    "O1_Whisper_large_v3": 8.841384987395175,
    "O2_Parakeet": 8.795081545505994,
    "O3_Qwen3_ASR_1_7B": 7.321088645367084,
    "O18_Cohere_Transcribe_2": 100 * 1299 / 38874,
    "O19_Cohere_Nano": 100 * 1878 / 38874,
    "MedASR": 100 * 13588 / 38874,
    "TranscribePsy2_0_6B": 100 * 1705 / 38874
}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def clean_reference(text):

    # Remove annotation markers, not lexical content.
    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:
        text = text.replace(marker, " ")

    remaining = re.findall(r"<[^>]+>", text)

    if remaining:
        raise ValueError(
            f"Unexpected reference markers: {remaining}"
        )

    return text

def normalized(text):
    return canonicalize(normalize(text))

def no_whitespace(text):
    return "".join(text.split())

split = read(
    root / "configs/primock57_split_v1.json"
)

cases = list(DEVELOPMENT)

assert len(cases) == 12
assert set(cases) == set(split["development"])
assert len(split["evaluation_reserved"]) == 45

assert not (
    set(cases) & set(split["evaluation_reserved"])
)

assert output.is_dir(), "Run primary V4 evaluation first"
assert sha(root / "src/evaluate_asr_development.py") == "ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22"
primary_path = output / "model_summary.csv"
assert primary_path.is_file()
with primary_path.open(encoding="utf-8", newline="") as f:
    primary_rows = list(csv.DictReader(f))
assert len(primary_rows) == 8
assert {r["model"] for r in primary_rows} == set(models)
for r in primary_rows:
    assert abs(float(r["wer_pct"]) - primary_wer[r["model"]]) < 0.0001
    assert abs(float(r["cer_pct"]) - primary_cer[r["model"]]) < 0.0001
print("Primary V4 consistency: PASS")

rows = []
inputs = []
reference_cache = {}
audio_identity = {}

for model, experiment in models.items():

    print("\nScoring:", model)

    for case in cases:

        rp = reference_path(root, case)

        ap = (
            root / "results/asr"
            / experiment / case
            / "asr_transcript.json"
        )

        reference = read(rp)
        asr = read(ap)

        assert reference["case_id"] == case
        assert asr["case_id"] == case

        assert (
            reference["dataset_commit"]
            == DATASET_COMMIT
        )

        assert (
            asr["dataset_commit"]
            == DATASET_COMMIT
        )

        inputs.append({
            "model": model,
            "case_id": case,
            "reference_sha256": sha(rp),
            "asr_sha256": sha(ap)
        })

        for role in ["doctor", "patient"]:

            key = (case, role)

            details = asr["roles"][role]

            identity = (
                details["audio_sha256"],
                details["audio_duration_seconds"]
            )

            if key not in audio_identity:
                audio_identity[key] = identity
            else:
                assert audio_identity[key] == identity

            utterances = [
                u for u in reference["utterances"]
                if u["speaker"] == role
            ]

            # Preserve the reference utterance order.
            ref = normalized(
                " ".join(
                    clean_reference(u["text"])
                    for u in utterances
                )
            )

            # Preserve generated word order.
            # Do not sort or filter by timestamps.
            words = [
                word["text"]
                for segment in details["segments"]
                for word in segment.get("words", [])
            ]

            hyp = normalized(" ".join(words))

            assert ref.strip()
            assert words

            if key not in reference_cache:
                reference_cache[key] = ref
            else:
                assert reference_cache[key] == ref

            w = jiwer.process_words(ref, hyp)

            c = jiwer.process_characters(
                no_whitespace(ref),
                no_whitespace(hyp)
            )

            ref_words = (
                w.hits + w.substitutions + w.deletions
            )

            word_errors = (
                w.substitutions
                + w.deletions
                + w.insertions
            )

            ref_chars = (
                c.hits + c.substitutions + c.deletions
            )

            char_errors = (
                c.substitutions
                + c.deletions
                + c.insertions
            )

            rows.append({
                "model": model,
                "case_id": case,
                "speaker": role,
                "reference_words": ref_words,
                "substitutions": w.substitutions,
                "deletions": w.deletions,
                "insertions": w.insertions,
                "word_errors": word_errors,
                "wer_pct": 100 * word_errors / ref_words,
                "reference_characters": ref_chars,
                "character_substitutions": c.substitutions,
                "character_deletions": c.deletions,
                "character_insertions": c.insertions,
                "character_errors": char_errors,
                "cer_pct": 100 * char_errors / ref_chars
            })

        print("PASS:", case)

assert len(rows) == 192
assert len(reference_cache) == 24
assert len(audio_identity) == 24

def aggregate(group):

    fields = [
        "reference_words",
        "substitutions",
        "deletions",
        "insertions",
        "word_errors",
        "reference_characters",
        "character_substitutions",
        "character_deletions",
        "character_insertions",
        "character_errors"
    ]

    result = {
        field: sum(r[field] for r in group)
        for field in fields
    }

    result["wer_pct"] = (
        100 * result["word_errors"]
        / result["reference_words"]
    )

    result["cer_pct"] = (
        100 * result["character_errors"]
        / result["reference_characters"]
    )

    return result

summary = []
case_summary = []
speaker_summary = []

for model in models:

    group = [
        r for r in rows if r["model"] == model
    ]

    assert len(group) == 24

    result = {
        "model": model,
        **aggregate(group)
    }

    result["primary_wer_pct"] = primary_wer[model]
    result["primary_cer_pct"] = primary_cer[model]

    result["wer_change_pp"] = (
        result["wer_pct"] - primary_wer[model]
    )

    result["cer_change_pp"] = (
        result["cer_pct"] - primary_cer[model]
    )

    summary.append(result)

    for case in cases:

        subset = [
            r for r in group if r["case_id"] == case
        ]

        assert len(subset) == 2

        case_summary.append({
            "model": model,
            "case_id": case,
            **aggregate(subset)
        })

    for role in ["doctor", "patient"]:

        subset = [
            r for r in group if r["speaker"] == role
        ]

        assert len(subset) == 12

        speaker_summary.append({
            "model": model,
            "speaker": role,
            **aggregate(subset)
        })

assert len(summary) == 8
assert len(case_summary) == 96
assert len(speaker_summary) == 16

assert len({
    r["reference_words"] for r in summary
}) == 1

assert len({
    r["reference_characters"] for r in summary
}) == 1

# Exact historical pooled edit counts, taken from the archived reports.
regression_fields = ['reference_words', 'substitutions', 'deletions', 'insertions', 'word_errors', 'reference_characters', 'character_substitutions', 'character_deletions', 'character_insertions', 'character_errors']
expected_counts = {'B0_Whisper_small_en': (16446, 783, 1614, 271, 2668, 64522, 1220, 4885, 1182, 7287), 'O1_Whisper_large_v3': (16446, 680, 1354, 321, 2355, 64522, 1071, 4213, 1301, 6585), 'O2_Parakeet': (16446, 633, 1574, 292, 2499, 64522, 1006, 4570, 1212, 6788), 'O3_Qwen3_ASR_1_7B': (16446, 780, 829, 329, 1938, 64522, 1126, 2528, 1373, 5027), 'O18_Cohere_Transcribe_2': (16446, 594, 259, 522, 1375, 64522, 850, 1162, 1860, 3872), 'O19_Cohere_Nano': (16446, 733, 314, 684, 1731, 64522, 1117, 1354, 2609, 5080)}
expected_counts.update({
    "MedASR": (
        16446, 2711, 5537, 280, 8528,
        64522, 3908, 20123, 1061, 25092
    ),
    "TranscribePsy2_0_6B": (
        16446, 712, 261, 560, 1533,
        64522, 1002, 1228, 2101, 4331
    )
})

assert set(expected_counts) == set(models)
for row in summary:
    assert row["reference_words"] == 16446
    assert row["reference_characters"] == 64522
    actual = tuple(row[k] for k in regression_fields)
    assert actual == expected_counts[row["model"]], (row["model"], actual)
    print("Historical edit-count regression: PASS", row["model"])
print("Historical regression: 8/8 PASS")

baseline = summary[0]["wer_pct"]

for row in summary:

    row["full_wer_improvement_vs_baseline_pp"] = (
        baseline - row["wer_pct"]
    )

    row["full_relative_wer_reduction_pct"] = (
        100 * (baseline - row["wer_pct"]) / baseline
    )

for rank, row in enumerate(
    sorted(summary, key=lambda r: r["wer_pct"]), 1
):
    row["full_wer_rank"] = rank

for rank, row in enumerate(
    sorted(summary, key=lambda r: r["cer_pct"]), 1
):
    row["full_cer_rank"] = rank

exports = {
    "full_transcript_per_recording.csv": rows,
    "full_transcript_per_consultation.csv": case_summary,
    "full_transcript_speaker_summary.csv": speaker_summary,
    "full_transcript_model_summary.csv": summary
}

manifest_path = (
    output / "full_transcript_evaluation.json"
)

for filename in exports:
    assert not (output / filename).exists(), filename

assert not manifest_path.exists()

for filename, records in exports.items():

    with (output / filename).open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)

    print(filename, len(records), "rows")

manifest = {
    "policy_id": "full_transcript_sensitivity_v1",
    "scope": "12 development consultations only",
    "primary_policy_unchanged": True,
    "reserved_cases_scored": False,
    "timestamp_filtering": False,
    "reference_policy": (
        "All available lexical content; "
        "known uncertainty annotation markers removed"
    ),
    "hypothesis_policy": (
        "All common-format word entries in stored order"
    ),
    "normalization": (
        "Existing normalize and canonicalize functions"
    ),
    "cer_policy": "Whitespace removed",
    "aggregation": (
        "Separate recording alignment; pooled edit counts"
    ),
    "jiwer_version": version("jiwer"),
    "scorer_sha256": sha(
        root / "src/evaluate_asr_development.py"
    ),
    "historical_edit_count_regression": "8/8 PASS",
    "benchmark_version": 4,
    "inputs": inputs,
    "summary": summary
}

with manifest_path.open("x", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("\nFULL TRANSCRIPT RESULTS")

for row in sorted(
    summary, key=lambda r: r["full_wer_rank"]
):
    print(json.dumps(row, indent=2))

print("\nSPEAKER ROLE RESULTS")

print(json.dumps(speaker_summary, indent=2))

print("\nReference consistency: PASS")
print("Audio identity consistency: PASS")
print("Recording comparisons: 192/192")
print("Reserved evaluation cases scored: 0")
print("FULL TRANSCRIPT SENSITIVITY ANALYSIS: PASS")
