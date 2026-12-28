import argparse
import hashlib
import json
import time

from collections import Counter
from pathlib import Path

import identify_speaker_roles_development_v1 as rule
import identify_speaker_roles_llm_development_v1 as llm


SOURCE = Path(
    "results/asr/azure_mai25_mixed_development_v1"
)

OUTPUT = Path(
    "results/asr/"
    "azure_mai25_hybrid_role_attribution_dev_v1"
)

CASES = {
    "day1_consultation07": (2769, 2),
    "day2_consultation07": (1348, 2),
    "day3_consultation06": (611, 3)
}

EXPECTED_NATIVE = {
    "day1_consultation07": (
        "7eaf4cf35718724c99fbd835938d48cbb"
        "641d45fa50f1292f561e9bf1018acf3"
    ),
    "day2_consultation07": (
        "9ab412f8677951310543b816a79d7f50"
        "cd4a2a669887b530ae42c34b05750751"
    ),
    "day3_consultation06": (
        "6be6fb4241be291befefa15cfe2a71e7"
        "3b15a1f508547454d0770eddf9e5ea30"
    )
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, value):

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            value,
            file,
            indent=2,
            ensure_ascii=False
        )


def verify_source():

    evidence_path = SOURCE / "evidence_sha256.json"

    evidence = read_json(evidence_path)

    for name, expected in evidence.items():

        assert sha256(
            SOURCE / name
        ) == expected, name

    summary = read_json(
        SOURCE / "development_summary_v1.json"
    )

    assert summary["consultations"] == 3
    assert summary["technical_status"] == "PASS"
    assert summary["reserved_cases_used"] is False
    assert summary["reference_transcripts_supplied"] is False
    assert summary["ground_truth_roles_supplied"] is False

    assert rule.GAP_SECONDS == 1.5
    assert rule.MIN_CUE_TURNS == 3
    assert rule.MIN_SCORE_MARGIN == 0.05

    assert llm.MODEL == "qwen2.5:3b"

    return {
        "source_manifest_sha256": sha256(evidence_path),
        "adapter_sha256": sha256(Path(__file__)),
        "rule_module_sha256": sha256(
            Path(rule.__file__)
        ),
        "llm_module_sha256": sha256(
            Path(llm.__file__)
        )
    }


def role_counts(words, field):

    counts = Counter(
        word[field] for word in words
    )

    return {
        role: counts[role]
        for role in ["doctor", "patient", "UNKNOWN"]
    }


def prepare_case(case):

    native_path = (
        SOURCE / "recordings" / case
        / "native_response.json"
    )

    assert sha256(native_path) == EXPECTED_NATIVE[case]

    native = read_json(native_path)

    words = []

    for phrase_index, phrase in enumerate(
        native["phrases"]
    ):

        speaker = str(phrase["speaker"])

        assert speaker not in {"None", ""}

        for word_index, word in enumerate(
            phrase["words"]
        ):

            text = word["text"]

            assert isinstance(text, str)
            assert text.strip()

            start = word["offsetMilliseconds"] / 1000

            end = start + (
                word["durationMilliseconds"] / 1000
            )

            assert end > start >= 0

            words.append({
                "native_word_index": len(words),
                "native_phrase_index": phrase_index,
                "native_phrase_word_index": word_index,
                "native_speaker": speaker,
                "text": text,
                "start_seconds": start,
                "end_seconds": end
            })

    expected_words, expected_speakers = CASES[case]

    assert len(words) == expected_words

    native_counts = Counter(
        word["native_speaker"]
        for word in words
    )

    assert len(native_counts) == expected_speakers

    ranked = sorted(
        native_counts,
        key=lambda speaker: (
            -native_counts[speaker],
            speaker
        )
    )

    selected = sorted(ranked[:2])

    aliases = dict(
        zip(selected, llm.SPEAKERS)
    )

    # Speaker labels are arbitrary aliases,
    # not semantic clinical roles.

    for speaker in ranked[2:]:

        aliases[speaker] = "UNKNOWN"

    words.sort(
        key=lambda word: (
            word["start_seconds"],
            word["native_word_index"]
        )
    )

    reordered_entries = 0

    for index, word in enumerate(words):

        word["word_index"] = index

        reordered_entries += (
            index != word["native_word_index"]
        )

        label = aliases[word["native_speaker"]]

        # Compatibility field for existing turn builders.
        # This is native Azure attribution, not Pyannote
        # exclusive diarization.

        word["assignments"] = {
            "exclusive": {
                "speaker": label
            }
        }

    turns = rule.build_turns(words)

    scores = {
        speaker: rule.score_turns(turns, speaker)
        for speaker in llm.SPEAKERS
    }

    mapping, margin, status = (
        rule.identify_roles(scores)
    )

    for word in words:

        speaker = word["assignments"]["exclusive"]["speaker"]

        word["rule_role"] = mapping.get(
            speaker, "UNKNOWN"
        )

    extra_words = sum(
        word["assignments"]["exclusive"]["speaker"]
        == "UNKNOWN"
        for word in words
    )

    summary = {
        "case_id": case,
        "word_count": len(words),
        "native_speaker_counts": dict(native_counts),
        "speaker_aliases": aliases,
        "additional_cluster_words": extra_words,
        "reordered_entries": reordered_entries,
        "predicted_speaker_turns": len(turns),
        "speaker_scores": scores,
        "rule_mapping": mapping,
        "rule_score_margin": margin,
        "rule_mapping_status": status,
        "rule_role_counts": role_counts(
            words, "rule_role"
        ),
        "llm_fallback_required": (
            status == "ABSTAINED"
        )
    }

    return {
        "case_id": case,
        "native_sha256": sha256(native_path),
        "reference_transcript_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "summary": summary,
        "words": words
    }


def make_request(words):

    turns = llm.build_turns(words)

    assert {
        turn["speaker"] for turn in turns
    } == set(llm.SPEAKERS)

    conversation = "\n".join(
        f'{turn["speaker"]}: {turn["text"]}'
        for turn in turns
    )

    return {
        "model": llm.MODEL,
        "messages": [
            {
                "role": "system",
                "content": llm.SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "Identify the two clinical speaker roles "
                    "from the following conversation:\n\n"
                    + conversation
                )
            }
        ],
        "format": llm.SCHEMA,
        "stream": False,
        "options": llm.OPTIONS,
        "keep_alive": 0
    }


def inspect_cases():

    evidence = verify_source()

    rule.offline_tests()

    outputs = [
        prepare_case(case)
        for case in CASES
    ]

    assert sum(
        len(result["words"])
        for result in outputs
    ) == 4728

    for result in outputs:

        print(json.dumps(
            result["summary"],
            indent=2
        ))

    return evidence, outputs


def prepare():

    assert not OUTPUT.exists()

    evidence, outputs = inspect_cases()

    OUTPUT.mkdir(exist_ok=False)

    prepared = OUTPUT / "prepared"
    requests_root = OUTPUT / "requests"

    prepared.mkdir()
    requests_root.mkdir()

    fallbacks = []

    for result in outputs:

        case = result["case_id"]

        write_json(
            prepared / f"{case}.json",
            result
        )

        if result["summary"]["llm_fallback_required"]:

            fallbacks.append(case)

            payload = make_request(
                result["words"]
            )

            write_json(
                requests_root / f"{case}.json",
                payload
            )

    frozen = {
        **evidence,
        "additional_cluster_policy":
            "retain_two_largest_clusters_extra_unknown",
        "strict_sensitivity_policy":
            "all_unknown_if_native_speaker_count_not_two",
        "policy_selected_after_development_asr_results": True,
        "reference_transcripts_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "fallback_cases": fallbacks,
        "prepared_sha256": {
            path.relative_to(OUTPUT).as_posix(): sha256(path)
            for path in sorted(OUTPUT.rglob("*"))
            if path.is_file()
        }
    }

    write_json(
        OUTPUT / "input_freeze_v1.json",
        frozen
    )

    print("LLM fallback cases:", fallbacks)
    print("Planned local LLM requests:", len(fallbacks))
    print("Azure requests: 0")

    print("\nAZURE ROLE PREPARATION: PASS")


def execute():

    current = verify_source()

    freeze = read_json(
        OUTPUT / "input_freeze_v1.json"
    )

    for field, expected in current.items():

        assert freeze[field] == expected, field

    for name, expected in (
        freeze["prepared_sha256"].items()
    ):

        assert sha256(
            OUTPUT / name
        ) == expected, name

    fallbacks = freeze["fallback_cases"]

    identity = None

    if fallbacks:

        identity = llm.model_identity()

        assert identity["digest"] == (
            "357c53fb659c5076de1d65ccb0b397446"
            "227b71a42be9d1603d46168015c9e4b"
        )

    predictions = OUTPUT / "predictions"
    native_root = OUTPUT / "llm_native"

    assert not predictions.exists()
    assert not native_root.exists()

    predictions.mkdir()
    native_root.mkdir()

    summaries = []

    for case in CASES:

        result = read_json(
            OUTPUT / "prepared" / f"{case}.json"
        )

        words = result["words"]
        summary = result["summary"]

        fallback = summary["llm_fallback_required"]

        assert fallback == (case in fallbacks)

        elapsed = 0.0
        prompt_tokens = 0
        generated_tokens = 0

        if fallback:

            request_path = (
                OUTPUT / "requests" / f"{case}.json"
            )

            payload = read_json(request_path)

            assert payload == make_request(words)

            print(
                "\nLocal LLM fallback:", case,
                flush=True
            )

            start = time.perf_counter()

            response = llm.api("/api/chat", payload)

            elapsed = time.perf_counter() - start

            write_json(
                native_root / f"{case}.json",
                response
            )

            assert response["done"] is True

            assert response["done_reason"] == "stop"

            assert response["model"] == llm.MODEL

            prompt_tokens = response["prompt_eval_count"]

            generated_tokens = response["eval_count"]

            assert (
                prompt_tokens + generated_tokens
                < llm.OPTIONS["num_ctx"]
            )

            mapping = json.loads(
                response["message"]["content"]
            )

            llm.validate_mapping(mapping)

            selected_method = "LLM_FALLBACK"

        else:

            mapping = summary["rule_mapping"]

            selected_method = "RULE_BASED"

        for word in words:

            speaker = word[
                "assignments"
            ]["exclusive"]["speaker"]

            role = mapping.get(
                speaker, "UNKNOWN"
            )

            word["hybrid_role"] = role

            # Sensitivity condition: abstain on entire
            # consultation when cluster count is not two.

            word["strict_two_speaker_role"] = (
                role if CASES[case][1] == 2
                else "UNKNOWN"
            )

            if speaker == "UNKNOWN":

                assert role == "UNKNOWN"

        summary.update({
            "selected_method": selected_method,
            "hybrid_mapping": mapping,
            "hybrid_role_counts": role_counts(
                words, "hybrid_role"
            ),
            "strict_role_counts": role_counts(
                words, "strict_two_speaker_role"
            ),
            "llm_runtime_seconds": elapsed,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens
        })

        assert sum(
            summary["hybrid_role_counts"].values()
        ) == len(words)

        write_json(
            predictions / f"{case}.json",
            result
        )

        summaries.append(summary)

        print(json.dumps(summary, indent=2))

    total = sum(
        row["word_count"] for row in summaries
    )

    assert total == 4728

    pooled = {}

    for field in [
        "rule_role_counts",
        "hybrid_role_counts",
        "strict_role_counts"
    ]:

        counts = Counter()

        for row in summaries:

            counts.update(row[field])

        assert sum(counts.values()) == total

        known = counts["doctor"] + counts["patient"]

        pooled[field] = {
            "doctor": counts["doctor"],
            "patient": counts["patient"],
            "UNKNOWN": counts["UNKNOWN"],
            "known_role_coverage_percent":
                known / total * 100
        }

    summary = {
        "consultations": len(summaries),
        "total_word_entries": total,
        "local_llm_requests": len(fallbacks),
        "local_model_identity": identity,
        "total_llm_runtime_seconds": sum(
            row["llm_runtime_seconds"]
            for row in summaries
        ),
        "external_api_requests": 0,
        "reference_transcripts_used": False,
        "ground_truth_roles_used": False,
        "reserved_cases_used": False,
        "clinical_role_accuracy_evaluated": False,
        "pooled": pooled,
        "recording_results": summaries
    }

    write_json(
        OUTPUT / "hybrid_role_summary_v1.json",
        summary
    )

    evidence = {
        path.relative_to(OUTPUT).as_posix(): sha256(path)
        for path in sorted(OUTPUT.rglob("*"))
        if path.is_file()
    }

    write_json(
        OUTPUT / "prediction_freeze_v1.json",
        {
            "evidence_sha256": evidence,
            "reference_evaluation_performed": False
        }
    )

    print("\nPOOLED RESULTS:")

    print(json.dumps(pooled, indent=2))

    print("Local LLM requests:", len(fallbacks))

    print(
        "Total LLM runtime seconds:",
        summary["total_llm_runtime_seconds"]
    )

    print("External API requests: 0")
    print("Reserved cases used: False")

    print("\nAZURE HYBRID ROLE IDENTIFICATION: PASS")


def main():

    parser = argparse.ArgumentParser()

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--dry-run", action="store_true"
    )

    modes.add_argument(
        "--prepare", action="store_true"
    )

    modes.add_argument(
        "--execute", action="store_true"
    )

    args = parser.parse_args()

    if args.dry_run:

        _, outputs = inspect_cases()

        print(
            "Planned local LLM requests:",
            sum(
                row["summary"]["llm_fallback_required"]
                for row in outputs
            )
        )

        print("New inference: False")

        print("\nAZURE ROLE DRY RUN: PASS")

    elif args.prepare:

        prepare()

    else:

        execute()


if __name__ == "__main__":

    main()
