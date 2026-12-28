import argparse
import hashlib
import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ASR = Path("results/asr")
EVAL = Path("results/evaluation")

RULE = ASR / "cohere_pyannote_role_attribution_dev_v1"
LLM = ASR / "cohere_pyannote_llm_role_attribution_dev_v1"

ALIGNMENT = ASR / "cohere_pyannote_alignment_dev_v1"

OUTPUT = ASR / "cohere_pyannote_hybrid_role_attribution_dev_v1"

EVAL_OUTPUT = (
    EVAL / "cohere_pyannote_hybrid_role_attribution_dev_v1"
)

LLM_EVAL = (
    EVAL / "cohere_pyannote_llm_role_attribution_dev_v1"
)

RULE_EVAL = (
    EVAL / "cohere_pyannote_role_attribution_dev_v1"
)

WER_EVAL = (
    EVAL / "cohere_pyannote_role_constrained_wer_dev_v1"
)

CASES = [
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
]

MODES = ["exclusive", "regular"]

SPEAKERS = ["SPEAKER_00", "SPEAKER_01"]

POLICY = (
    "retain_assigned_rule_mapping_else_use_frozen_llm_mapping"
)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, content):

    with path.open("x", encoding="utf-8") as file:

        json.dump(content, file, indent=2)


def verify_manifest(root, manifest):

    for name, expected in manifest.items():

        assert sha256(root / name) == expected, (
            f"Integrity failure: {root / name}"
        )


def verify_sources():

    rule_freeze_path = RULE / "prediction_freeze_v1.json"
    llm_freeze_path = LLM / "prediction_freeze_v1.json"

    rule_freeze = read_json(rule_freeze_path)
    llm_freeze = read_json(llm_freeze_path)

    rule_manifest_path = RULE / "evidence_sha256.json"

    rule_manifest = read_json(rule_manifest_path)

    assert rule_manifest == rule_freeze["evidence_files"]

    assert sha256(rule_manifest_path) == (
        rule_freeze["evidence_manifest_sha256"]
    )

    verify_manifest(RULE, rule_manifest)

    verify_manifest(
        LLM,
        llm_freeze["evidence_sha256"]
    )

    verify_manifest(
        ALIGNMENT,
        read_json(ALIGNMENT / "evidence_sha256.json")
    )

    assert rule_freeze[
        "reference_transcript_used_in_prediction"
    ] is False

    assert rule_freeze[
        "ground_truth_roles_used_in_prediction"
    ] is False

    assert rule_freeze["reserved_cases_used"] is False

    assert llm_freeze[
        "reference_evaluation_performed"
    ] is False

    llm_input = read_json(LLM / "input_freeze_v1.json")

    for field in [
        "reference_transcripts_supplied",
        "rule_based_predictions_supplied",
        "reserved_cases_used"
    ]:

        assert llm_input[field] is False

    print("Frozen rule evidence: PASS")
    print("Frozen LLM evidence: PASS")
    print("Original alignment evidence: PASS")

    return {
        "rule_prediction_freeze_sha256": sha256(
            rule_freeze_path
        ),
        "llm_prediction_freeze_sha256": sha256(
            llm_freeze_path
        ),
        "alignment_manifest_sha256": sha256(
            ALIGNMENT / "evidence_sha256.json"
        )
    }


def extract_mapping(prediction):

    summary = prediction["summary"]

    mapping = {
        speaker: summary["role_mapping"][speaker]
        for speaker in SPEAKERS
    }

    status = summary["role_mapping_status"]

    if status == "ASSIGNED":

        assert set(mapping.values()) == {
            "doctor", "patient"
        }

    else:

        assert status == "ABSTAINED"

        assert set(mapping.values()) == {"UNKNOWN"}

    return mapping, status


def load_case(case):

    rule_path = RULE / f"{case}.json"

    llm_path = LLM / "predictions" / f"{case}.json"

    alignment_path = ALIGNMENT / f"{case}.json"

    rule = read_json(rule_path)
    llm = read_json(llm_path)
    alignment = read_json(alignment_path)

    assert rule["case_id"] == case
    assert llm["case_id"] == case

    assert rule["alignment_evidence_sha256"] == (
        sha256(alignment_path)
    )

    assert llm["source_sha256"] == sha256(alignment_path)

    source_words = alignment["words"]

    for prediction in [rule, llm]:

        mapping, _ = extract_mapping(prediction)

        assert len(prediction["words"]) == len(
            source_words
        )

        for source, predicted in zip(
            source_words,
            prediction["words"]
        ):

            original = {
                k: v
                for k, v in predicted.items()
                if k != "predicted_roles"
            }

            assert original == source

            for mode in MODES:

                expected = mapping.get(
                    source["assignments"][mode]["speaker"],
                    "UNKNOWN"
                )

                assert predicted["predicted_roles"][mode] == (
                    expected
                )

    return rule, llm, {
        "rule_prediction_sha256": sha256(rule_path),
        "llm_prediction_sha256": sha256(llm_path),
        "alignment_sha256": sha256(alignment_path)
    }


def role_entries(prediction):

    return [
        {
            "word_index": word["word_index"],
            "predicted_roles": word["predicted_roles"]
        }
        for word in prediction["words"]
    ]


def hybrid_case(case):

    rule, llm, hashes = load_case(case)

    _, rule_status = extract_mapping(rule)

    selected = (
        rule if rule_status == "ASSIGNED"
        else llm
    )

    method = (
        "rule_based"
        if rule_status == "ASSIGNED"
        else "llm_fallback"
    )

    mapping, status = extract_mapping(selected)

    entries = role_entries(selected)

    runtime = float(
        llm["summary"]["runtime_seconds"]
    )

    return {
        "case_id": case,
        "policy": POLICY,
        "selected_method": method,
        "rule_mapping_status": rule_status,
        "role_mapping_status": status,
        "role_mapping": mapping,
        "source_hashes": hashes,
        "word_entries": len(entries),
        "role_counts": {
            mode: dict(Counter(
                entry["predicted_roles"][mode]
                for entry in entries
            ))
            for mode in MODES
        },
        "historical_llm_runtime_seconds": runtime,
        "estimated_fallback_llm_runtime_seconds": (
            runtime if method == "llm_fallback" else 0.0
        ),
        "predictions": entries
    }


def prepare(execute):

    source_freezes = verify_sources()

    predictions = [
        hybrid_case(case)
        for case in CASES
    ]

    assert sum(
        item["word_entries"] for item in predictions
    ) == 4598

    assert verify_sources() == source_freezes

    assert not OUTPUT.exists(), (
        "Hybrid prediction directory already exists."
    )

    for item in predictions:

        print(
            item["case_id"],
            "|", item["selected_method"],
            "|", item["role_mapping_status"],
            "| Entries:", item["word_entries"]
        )

    if not execute:

        print("\nHYBRID PREPARATION DRY RUN: PASS")
        return

    OUTPUT.mkdir(parents=True, exist_ok=False)

    for item in predictions:

        write_json(
            OUTPUT / f'{item["case_id"]}.json',
            item
        )

    summary = {
        "experiment_id": (
            "cohere_pyannote_hybrid_role_attribution_dev_v1"
        ),
        "policy": POLICY,
        "evaluation_type": "retrospective_prediction_replay",
        "consultations": len(predictions),
        "word_entries": sum(
            item["word_entries"] for item in predictions
        ),
        "selection_counts": dict(Counter(
            item["selected_method"]
            for item in predictions
        )),
        "reference_annotations_used_for_selection": False,
        "reserved_cases_used": False,
        "new_model_inference": False,
        "new_api_requests": 0
    }

    write_json(
        OUTPUT / "hybrid_prediction_summary_v1.json",
        summary
    )

    hashes = {
        path.name: sha256(path)
        for path in sorted(OUTPUT.glob("*.json"))
    }

    write_json(
        OUTPUT / "prediction_freeze_v1.json",
        {
            "policy": POLICY,
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "script_sha256": sha256(Path(__file__)),
            "source_freezes": source_freezes,
            "evidence_sha256": hashes,
            "reference_annotations_used_for_selection": False,
            "reserved_cases_used": False
        }
    )

    print(json.dumps(summary, indent=2))

    print("\nHYBRID PREDICTION FREEZE: PASS")


def verified_evaluation(root, name):

    manifest = read_json(root / "evidence_sha256.json")

    verify_manifest(root, manifest)

    return read_json(root / name)


def evaluate():

    assert not EVAL_OUTPUT.exists(), (
        "Hybrid evaluation directory already exists."
    )

    source_freezes = verify_sources()

    hybrid_freeze_path = OUTPUT / "prediction_freeze_v1.json"

    freeze = read_json(hybrid_freeze_path)

    assert freeze["policy"] == POLICY

    assert freeze["script_sha256"] == sha256(
        Path(__file__)
    )

    assert freeze["source_freezes"] == source_freezes

    verify_manifest(
        OUTPUT,
        freeze["evidence_sha256"]
    )

    assert freeze[
        "reference_annotations_used_for_selection"
    ] is False

    assert freeze["reserved_cases_used"] is False

    llm_eval = verified_evaluation(
        LLM_EVAL,
        "evaluation_summary_v1.json"
    )

    rule_eval = verified_evaluation(
        RULE_EVAL,
        "evaluation_summary_v1.json"
    )

    wer_eval = verified_evaluation(
        WER_EVAL,
        "role_constrained_wer_summary_v1.json"
    )

    assert sha256(
        RULE_EVAL / "evaluation_summary_v1.json"
    ) == llm_eval["rule_baseline_summary_sha256"]

    assert sha256(
        WER_EVAL / "role_constrained_wer_summary_v1.json"
    ) == llm_eval["wer_baseline_summary_sha256"]

    assert llm_eval["baseline_reproduction"] == "PASS"
    assert llm_eval["predictions_modified"] is False
    assert llm_eval["reserved_cases_used"] is False

    evaluated_llm = {
        row["case_id"]: row
        for row in llm_eval["recording_results"]
    }

    evaluated_rule = {
        row["case_id"]: row
        for row in rule_eval["recording_results"]
    }

    assert set(evaluated_llm) == set(CASES)
    assert set(evaluated_rule) == set(CASES)

    comparisons = []

    for case in CASES:

        hybrid = read_json(OUTPUT / f"{case}.json")

        assert hybrid == hybrid_case(case)

        rule, llm, source_hashes = load_case(case)

        assert evaluated_llm[case]["prediction_sha256"] == (
            source_hashes["llm_prediction_sha256"]
        )

        assert evaluated_rule[case]["prediction_sha256"] == (
            source_hashes["rule_prediction_sha256"]
        )

        assert evaluated_llm[case]["reference_sha256"] == (
            evaluated_rule[case]["reference_sha256"]
        )

        llm_mapping, _ = extract_mapping(llm)

        assert hybrid["role_mapping"] == llm_mapping, (
            "Hybrid mapping differs from evaluated LLM. "
            "Independent scoring required."
        )

        assert hybrid["predictions"] == role_entries(llm), (
            "Hybrid word-role predictions differ from LLM. "
            "Independent scoring required."
        )

        comparisons.append({
            "case_id": case,
            "selected_method": hybrid["selected_method"],
            "word_entries": hybrid["word_entries"],
            "exact_llm_prediction_equivalence": True,
            "hybrid_prediction_sha256": sha256(
                OUTPUT / f"{case}.json"
            ),
            "historical_llm_runtime_seconds": (
                hybrid["historical_llm_runtime_seconds"]
            ),
            "estimated_fallback_llm_runtime_seconds": (
                hybrid["estimated_fallback_llm_runtime_seconds"]
            )
        })

        print(
            case,
            "|", hybrid["selected_method"],
            "| Exact LLM prediction equivalence: PASS"
        )

    full_runtime = sum(
        item["historical_llm_runtime_seconds"]
        for item in comparisons
    )

    fallback_runtime = sum(
        item["estimated_fallback_llm_runtime_seconds"]
        for item in comparisons
    )

    fallback_calls = sum(
        item["selected_method"] == "llm_fallback"
        for item in comparisons
    )

    assert abs(
        full_runtime - llm_eval["total_llm_runtime_seconds"]
    ) < 0.001

    summary = {
        "experiment_id": (
            "cohere_pyannote_hybrid_role_evaluation_dev_v1"
        ),
        "policy": POLICY,
        "evaluation_type": "retrospective_prediction_replay",
        "consultations": len(CASES),
        "metric_method": (
            "reuse_after_exact_word_role_and_mapping_equivalence"
        ),
        "hybrid_prediction_freeze_sha256": sha256(
            hybrid_freeze_path
        ),
        "llm_evaluation_summary_sha256": sha256(
            LLM_EVAL / "evaluation_summary_v1.json"
        ),
        "all_hybrid_predictions_equal_llm": True,
        "pooled": llm_eval["pooled"],
        "llm_only_historical_calls": len(CASES),
        "hybrid_estimated_llm_calls": fallback_calls,
        "historical_llm_only_runtime_seconds": full_runtime,
        "estimated_hybrid_llm_runtime_seconds": fallback_runtime,
        "estimated_llm_seconds_saved": (
            full_runtime - fallback_runtime
        ),
        "estimated_llm_runtime_reduction_percent": (
            100 * (1 - fallback_runtime / full_runtime)
        ),
        "actual_hybrid_end_to_end_latency_measured": False,
        "independent_validation": False,
        "new_model_inference": False,
        "new_api_requests": 0,
        "reserved_cases_used": False,
        "recording_results": comparisons
    }

    EVAL_OUTPUT.mkdir(parents=True, exist_ok=False)

    path = EVAL_OUTPUT / "evaluation_summary_v1.json"

    write_json(path, summary)

    write_json(
        EVAL_OUTPUT / "evidence_sha256.json",
        {path.name: sha256(path)}
    )

    primary = summary["pooled"]["exclusive"]

    metrics = primary["temporal_role_agreement"]

    print("\nEXCLUSIVE DIARIZATION RESULTS")

    print("Correct:", metrics["correct"])
    print("Incorrect:", metrics["incorrect"])
    print("Unknown:", metrics["unknown"])

    print(
        "Temporal role agreement (%):",
        round(metrics["overall_agreement_percent"], 4)
    )

    print(
        "Role-constrained WER (%):",
        round(primary["role_constrained_wer_percent"], 4)
    )

    print("\nLLM calls - historical:", len(CASES))
    print("LLM calls - hybrid estimate:", fallback_calls)

    print(
        "LLM-only runtime seconds:",
        round(full_runtime, 3)
    )

    print(
        "Estimated hybrid LLM runtime seconds:",
        round(fallback_runtime, 3)
    )

    print(
        "Estimated LLM runtime reduction (%):",
        round(
            summary["estimated_llm_runtime_reduction_percent"],
            4
        )
    )

    print("Actual hybrid latency measured: False")
    print("New model inference: False")
    print("Reserved cases used: False")

    print("\nHYBRID ROLE ATTRIBUTION EVALUATION: PASS")


def main():

    parser = argparse.ArgumentParser()

    arguments = parser.add_mutually_exclusive_group(
        required=True
    )

    arguments.add_argument(
        "--dry-run",
        action="store_true"
    )

    arguments.add_argument(
        "--prepare",
        action="store_true"
    )

    arguments.add_argument(
        "--evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    if args.dry_run:

        prepare(execute=False)

    elif args.prepare:

        prepare(execute=True)

    else:

        evaluate()


if __name__ == "__main__":

    main()
