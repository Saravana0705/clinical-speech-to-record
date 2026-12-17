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

for case, role, index in targets:

    print("\n" + "=" * 70)
    print(case, role, "item:", index)
    print("=" * 70)

    data = json.loads(
        (root / case / "asr_transcript.json")
        .read_text(encoding="utf-8")
    )

    words = [
        word
        for segment in data["roles"][role]["segments"]
        for word in segment.get("words", [])
    ]

    target = words[index]

    start = float(target["start_seconds"])
    end = float(target["end_seconds"])

    print("Target word:", target.get("text"))
    print("Start:", start)
    print("End:", end)
    print("Duration:", end - start)
    print("Midpoint:", (start + end) / 2)

    print("\nNeighbouring timestamp items:")

    for i in range(
        max(0, index - 5),
        min(len(words), index + 6)
    ):

        w = words[i]

        print(
            "TARGET" if i == index else "      ",
            i,
            w.get("text"),
            w["start_seconds"],
            w["end_seconds"]
        )

    references = [
        p
        for subset in ["pilot", "development"]
        for p in (reference_root / subset).rglob(
            f"{case}_reference_transcript.json"
        )
    ]

    assert len(references) == 1

    reference = json.loads(
        references[0].read_text(encoding="utf-8")
    )

    print("\nReference path:", references[0])
    print("Reference keys:", list(reference))

    for key, value in reference.items():

        if isinstance(value, dict):
            print(key, "dictionary keys:", list(value))

        elif isinstance(value, list):
            print(key, "list length:", len(value))

            if value and isinstance(value[0], dict):
                print("First item keys:", list(value[0]))

    native_path = (
        root / "native" / case / f"{role}.json"
    )

    if native_path.is_file():

        native = json.loads(
            native_path.read_text(encoding="utf-8")
        )

        print("\nNative output keys:", list(native))

        for key, value in native.items():

            if isinstance(value, list):
                print(key, "list length:", len(value))

                if value and isinstance(value[0], dict):
                    print(
                        "First item keys:",
                        list(value[0])
                    )

            elif isinstance(value, dict):
                print(key, "dictionary keys:", list(value))

    else:
        print("Native path requires further inspection.")

print("\nTARGETED TIMESTAMP INSPECTION: COMPLETE")
