import csv
import sys
import json
import math
import hashlib
import jiwer

from pathlib import Path
from importlib.metadata import version

sys.path.insert(0, str(Path("src").resolve()))

from evaluate_asr_development import score_speaker

assert version("jiwer") == "4.0.0"

root = Path(".")

cases = [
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

models = {
    "B0_Whisper_small_en": (
        "small_en_cpu_int8_words_v2",
        "",
        (356, 875, 66),
        0.13110279995956736,
        0.08800226372382569
    ),

    "O1_Whisper_large_v3": (
        "large_v3_gpu_fp16_words_dev_v1",
        "large-v3",
        (374, 670, 209),
        0.12665521075507935,
        0.08841384987395175
    ),

    "O2_Parakeet": (
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",
        "",
        (293, 829, 160),
        0.12958657636712828,
        0.08795081545505994
    ),

    "O3_Qwen3_ASR_1_7B": (
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2",
        "",
        (400, 425, 281),
        0.11179621954917618,
        0.07321088645367084
    ) ,
    "O18_Cohere_Transcribe_2": (
        "cohere_transcribe_2_gpu_fp16_words_dev_v1", "",
        (254, 113, 125), 492/9893, 0.033415650563358543
    ),
    "O19_Cohere_Nano": (
        "cohere_transcribe_2_nano_gpu_fp16_words_dev_v1", "",
        (310, 130, 222), 662/9893, 0.04830992437104491
    )
    ,
    "MedASR": (
        "medasr_cpu_fp32_ctc_derived_words_dev_v1",
        "",
        (1646, 2878, 163),
        0.4737693318508036,
        0.34953953799454646
    )
    ,
    "TranscribePsy2_0_6B": (
        "transcribepsy2_0_6b_gpu_fp32_chunked_words_dev_v1",
        "",
        (325, 116, 196),
        0.06438896189224705,
        0.043859649122807015
    )
}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

reference_root = root / "data/processed/primock57"

references = {}

for case in cases:

    matches = [
        p
        for subset in ["pilot", "development"]
        for p in (reference_root / subset).rglob(
            f"{case}_reference_transcript.json"
        )
    ]

    assert len(matches) == 1, case

    references[case] = matches[0]

baseline_report = read(
    root / "results/evaluation"
    / "asr_development_clear_intervals_spelling_v2"
    / "development_wer_report.json"
)

baseline_inputs = {
    row["case_id"]: row
    for row in baseline_report["inputs"]
}

assert set(baseline_inputs) == set(cases)

for case in cases:

    assert (
        sha(references[case])
        == baseline_inputs[case]["reference_sha256"]
    ), f"Reference hash mismatch: {case}"

print("Reference SHA256 verification: PASS")
print("jiwer version:", version("jiwer"))

input_hashes = {}
assert hashlib.sha256(Path("src/evaluate_asr_development.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == "ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22"
all_rows = []
baseline_rows = {}

for label, settings in models.items():

    experiment, subdir, expected_sdi, expected_wer, expected_cer = settings

    directory = (
        root / "results/asr"
        / experiment / subdir
    )

    manifest_root = root / "results/asr" / experiment
    if label.startswith(("O18_", "O19_")):
        evidence = root / "results/asr/cohere_development_evidence_v1"
        manifest_path = evidence / "cohere_development_evidence_manifest_v1.csv"
        assert sha(manifest_path) == "39d66ab2351255c6a1c0b08515640e77e72c48fe75c8fd5ed9551304c4a7114d"
        with manifest_path.open(encoding="utf-8", newline="") as f:
            entries = list(csv.DictReader(f))
        assert len(entries) == 181
        assert len({r["relative_path"] for r in entries}) == 181
        for entry in entries:
            path = evidence / entry["relative_path"]
            assert path.stat().st_size == int(entry["size_bytes"])
            assert sha(path) == entry["sha256"], path
        directory = evidence / "scoring_v1/common" / experiment
        assert {p.parent.name for p in directory.glob("*/asr_transcript.json")} == set(cases)
    elif label == "MedASR":

        evidence = (
            root / "results/asr"
            / "medasr_development_evidence_v1"
        )

        manifest_path = (
            evidence
            / "medasr_development_evidence_manifest_v1.json"
        )

        manifest = read(manifest_path)

        assert manifest["experiment_id"] == experiment
        assert manifest["development_cases"] == 12
        assert manifest["recordings"] == 24
        assert manifest["common_transcripts"] == 12
        assert manifest["reserved_evaluation_cases_used"] is False

        assert len(manifest["files"]) == 136

        for name, metadata in manifest["files"].items():

            path = evidence / name

            assert path.is_file(), path
            assert path.stat().st_size == metadata["bytes"], path
            assert sha(path) == metadata["sha256"], path

        actual_files = {
            p.relative_to(evidence).as_posix()
            for p in evidence.rglob("*")
            if p.is_file() and p != manifest_path
        }

        assert actual_files == set(manifest["files"])

        directory = evidence / "development/common"

        assert {
            p.parent.name
            for p in directory.glob("*/asr_transcript.json")
        } == set(cases)

        print("MedASR evidence verification: PASS")

    elif label == "TranscribePsy2_0_6B":

        evidence = (
            root / "results/asr"
            / "transcribepsy2_development_evidence_v1"
        )

        manifest_path = (
            evidence
            / "transcribepsy2_development_evidence_manifest_v1.json"
        )

        manifest = read(manifest_path)

        assert manifest["experiment_id"] == experiment
        assert manifest["development_cases"] == 12
        assert manifest["recordings"] == 24
        assert manifest["completed_chunks"] == 80
        assert manifest["common_transcripts"] == 12
        assert manifest["reserved_evaluation_cases_used"] is False

        assert len(manifest["files"]) == 206

        for name, metadata in manifest["files"].items():

            path = evidence / name

            assert path.is_file(), path
            assert path.stat().st_size == metadata["bytes"], path
            assert sha(path) == metadata["sha256"], path

        actual_files = {
            p.relative_to(evidence).as_posix()
            for p in evidence.rglob("*")
            if p.is_file() and p != manifest_path
        }

        assert actual_files == set(manifest["files"])

        directory = evidence / "common"

        assert {
            p.parent.name
            for p in directory.glob("*/asr_transcript.json")
        } == set(cases)

        print("TranscribePsy2 evidence verification: PASS")

    elif subdir or label != "B0_Whisper_small_en":
        manifest = read(manifest_root / "completion_manifest.json")
        assert manifest["completed_case_runs"] == 12
        expected_paths = {(Path(subdir) / c / "asr_transcript.json").as_posix() for c in cases}
        assert set(manifest["transcripts"]) == expected_paths
        for name, digest in manifest["transcripts"].items():
            assert sha(manifest_root / name) == digest, name
    rows = []

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    for case in cases:

        reference = read(references[case])

        transcript_path = (
            directory / case / "asr_transcript.json"
        )

        assert transcript_path.is_file(), transcript_path

        if label == "B0_Whisper_small_en":

            assert (
                sha(transcript_path)
                == baseline_inputs[case]["asr_sha256"]
            ), f"Baseline hash mismatch: {case}"

        input_hashes[transcript_path.as_posix()] = sha(transcript_path)
        asr = read(transcript_path)

        for role in ["doctor", "patient"]:

            row = score_speaker(
                case,
                role,
                reference,
                asr
            )

            ref = "".join(
                row["normalized_reference"].split()
            )

            hyp = "".join(
                row["normalized_hypothesis"].split()
            )

            character_score = jiwer.process_characters(
                ref,
                hyp
            )

            row.update({
                "model": label,

                "reference_characters": (
                    character_score.hits
                    + character_score.substitutions
                    + character_score.deletions
                ),

                "character_substitutions":
                    character_score.substitutions,

                "character_deletions":
                    character_score.deletions,

                "character_insertions":
                    character_score.insertions
            })

            key = (case, role)

            if label == "B0_Whisper_small_en":

                baseline_rows[key] = row

            else:

                baseline = baseline_rows[key]

                for field in [
                    "normalized_reference",
                    "reference_words",
                    "reference_characters",
                    "reference_utterances_total",
                    "reference_utterances_excluded",
                    "reference_annotated_seconds",
                    "excluded_seconds"
                ]:

                    assert row[field] == baseline[field], (
                        label, case, role, field
                    )

            rows.append(row)

        print("PASS:", case)

    assert len(rows) == 24

    def total(field):
        return sum(row[field] for row in rows)

    ref_words = total("reference_words")

    substitutions = total("substitutions")
    deletions = total("deletions")
    insertions = total("insertions")

    word_errors = (
        substitutions + deletions + insertions
    )

    ref_chars = total("reference_characters")

    char_substitutions = total("character_substitutions")
    char_deletions = total("character_deletions")
    char_insertions = total("character_insertions")

    char_errors = (
        char_substitutions
        + char_deletions
        + char_insertions
    )

    wer = word_errors / ref_words
    cer = char_errors / ref_chars

    assert ref_words == 9893
    assert ref_chars == 38874

    assert (
        substitutions,
        deletions,
        insertions
    ) == expected_sdi

    assert math.isclose(
        wer, expected_wer,
        rel_tol=0,
        abs_tol=1e-12
    )

    assert math.isclose(
        cer, expected_cer,
        rel_tol=0,
        abs_tol=1e-12
    )

    print("\nReference words:", ref_words)
    print("Substitutions:", substitutions)
    print("Deletions:", deletions)
    print("Insertions:", insertions)
    print("Word errors:", word_errors)

    print("\nReference characters:", ref_chars)
    print("Character substitutions:", char_substitutions)
    print("Character deletions:", char_deletions)
    print("Character insertions:", char_insertions)
    print("Character errors:", char_errors)

    print(f"\nReproduced WER: {wer * 100:.10f}%")
    print(f"Expected WER:   {expected_wer * 100:.10f}%")

    print(f"Reproduced CER: {cer * 100:.10f}%")
    print(f"Expected CER:   {expected_cer * 100:.10f}%")

    print("\nSpeaker evaluations:", len(rows))
    print("Reference consistency: PASS")
    print("WER regression: PASS")
    print("CER regression: PASS")

    all_rows.extend(rows)

assert len(all_rows) == 192

print("\n" + "=" * 65)
print("INDEPENDENT BENCHMARK REGRESSION: PASS")
print("Models verified: 8/8")
print("Model-consultation combinations: 96/96")
print("Speaker evaluations: 192/192")
print("WER reproduction: 8/8")
print("CER reproduction: 8/8")
print("Identical normalized references: PASS")
print("=" * 65)
# Export numeric metrics only; never export normalized transcript text.
fields = ["reference_words", "substitutions", "deletions", "insertions",
          "reference_characters", "character_substitutions", "character_deletions",
          "character_insertions", "reference_annotated_seconds", "excluded_seconds",
          "hypothesis_word_entries_excluded", "zero_duration_word_entries"]

def aggregate(rows, **labels):
    out = dict(labels)
    out.update({f: sum(r[f] for r in rows) for f in fields})
    out["word_errors"] = sum(out[f] for f in fields[1:4])
    out["character_errors"] = sum(out[f] for f in fields[5:8])
    out["wer_pct"] = 100 * out["word_errors"] / out["reference_words"]
    out["cer_pct"] = 100 * out["character_errors"] / out["reference_characters"]
    return out

summary, consultations, speakers, roles = [], [], [], []
for model in models:
    rows = [r for r in all_rows if r["model"] == model]
    summary.append(aggregate(rows, model=model))
    for case in cases:
        subset = [r for r in rows if r["case_id"] == case]
        consultations.append(aggregate(subset, model=model, case_id=case))
        for r in subset:
            speakers.append(aggregate([r], model=model, case_id=case, speaker=r["speaker"]))
    for role in ["doctor", "patient"]:
        roles.append(aggregate([r for r in rows if r["speaker"] == role], model=model, speaker=role))
base = summary[0]
for r in summary:
    r["wer_reduction_pp"] = base["wer_pct"] - r["wer_pct"]
    r["relative_wer_reduction_pct"] = 100 * r["wer_reduction_pp"] / base["wer_pct"]
    r["cer_reduction_pp"] = base["cer_pct"] - r["cer_pct"]
assert [len(x) for x in [summary, consultations, speakers, roles]] == [8,96,192,16]
output = root / "results/evaluation/asr_open_model_comparison_v4"
output.mkdir(parents=True, exist_ok=False)
for name, rows in [("model_summary.csv", summary), ("per_consultation_comparison.csv", consultations), ("per_speaker_comparison.csv", speakers), ("speaker_role_summary.csv", roles)]:
    with (output / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), "rows")
verification = {"status":"PASS", "jiwer":version("jiwer"), "scorer_sha256_lf":hashlib.sha256(Path("src/evaluate_asr_development.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "reference_sha256":{c:sha(p) for c,p in references.items()}, "transcript_sha256":input_hashes, "speaker_evaluations":192, "pooled_regression":"PASS", "identical_normalized_references":"PASS"}
(output / "benchmark_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
(output / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
for r in roles:
    print(r["model"], r["speaker"], f'WER={r["wer_pct"]:.4f}% CER={r["cer_pct"]:.4f}%')
for model in models:
    rs = [r for r in consultations if r["model"] == model]
    best = min(rs, key=lambda r:r["wer_pct"])
    worst = max(rs, key=lambda r:r["wer_pct"])
    print(model, "best", best["case_id"], round(best["wer_pct"],4), "worst", worst["case_id"], round(worst["wer_pct"],4))
print("CONSOLIDATED ACCURACY EXPORT: PASS")
