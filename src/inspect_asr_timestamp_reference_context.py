import json
from pathlib import Path

root = Path(
    "results/asr/"
    "qwen3_asr_1_7b_gpu_fp16_words_dev_v2"
)

reference_root = Path("data/processed/primock57")

targets = [
    ("day5_consultation06", "patient", 603),
    ("day1_consultation08", "patient", 238),
    ("day1_consultation07", "doctor", 140),
    ("day2_consultation07", "patient", 481),
    ("day5_consultation02", "doctor", 821)
]

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def uncertain(utterance):
    return any(
        utterance.get(flag, False)
        for flag in [
            "contains_unsure_tag",
            "contains_unintelligible_tag",
            "contains_inaudible_speech_tag"
        ]
    )

for case, role, index in targets:

    print("\n" + "=" * 70)
    print(case, role, "item:", index)
    print("=" * 70)

    data = read(root / case / "asr_transcript.json")

    words = [
        word
        for segment in data["roles"][role]["segments"]
        for word in segment.get("words", [])
    ]

    target = words[index]

    start = float(target["start_seconds"])
    end = float(target["end_seconds"])
    midpoint = (start + end) / 2

    print("Target:", target)
    print("Midpoint:", midpoint)

    native = read(
        root / "native" / case / f"{role}.json"
    )

    stamps = native["native_result"]["time_stamps"]

    print("\nNative timestamp structure:")
    print("Type:", type(stamps).__name__)

    if isinstance(stamps, list) and stamps:

        print("Native item count:", len(stamps))
        print("Common item count:", len(words))
        print("First native item:", stamps[0])

        print("\nNative items near target index:")

        for i in range(
            max(0, index - 3),
            min(len(stamps), index + 4)
        ):
            print(i, stamps[i])

    matches = [
        p
        for subset in ["pilot", "development"]
        for p in (reference_root / subset).rglob(
            f"{case}_reference_transcript.json"
        )
    ]

    assert len(matches) == 1

    reference = read(matches[0])

    utterances = reference["utterances"]

    same_role = [
        u for u in utterances
        if u["speaker"] == role
    ]

    midpoint_matches = [
        u for u in same_role
        if float(u["start_seconds"]) <= midpoint
        < float(u["end_seconds"])
    ]

    excluded = [
        u for u in midpoint_matches
        if uncertain(u)
    ]

    print("\nMidpoint reference classification:")

    if excluded:
        print("UNCERTAINTY-TAGGED INTERVAL")
    elif midpoint_matches:
        print("CLEAR REFERENCE INTERVAL")
    else:
        print("GAP BETWEEN REFERENCE UTTERANCES")

    print("\nSame-speaker reference utterances:")

    for u in same_role:

        s = float(u["start_seconds"])
        e = float(u["end_seconds"])

        if e < start - 3 or s > end + 3:
            continue

        print(
            f"{s:.3f} - {e:.3f}",
            "UNCERTAIN" if uncertain(u) else "CLEAR",
            u["text"]
        )

    print("\nOther-speaker reference utterances:")

    for u in utterances:

        if u["speaker"] == role:
            continue

        s = float(u["start_seconds"])
        e = float(u["end_seconds"])

        if e < start - 3 or s > end + 3:
            continue

        print(
            f"{s:.3f} - {e:.3f}",
            "UNCERTAIN" if uncertain(u) else "CLEAR",
            u["text"]
        )

print("\nREFERENCE INTERVAL INSPECTION: COMPLETE")
