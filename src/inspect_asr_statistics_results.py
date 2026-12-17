import json
from pathlib import Path

models = {
    "Whisper small.en":
        "small_en_cpu_int8_words_v2",

    "Whisper large-v3":
        "large_v3_gpu_fp16_words_dev_v1/large-v3",

    "Parakeet":
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",

    "Qwen3-ASR 1.7B":
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2"
}

case = "day1_consultation08"

for model, experiment in models.items():

    directory = (
        Path("results/asr")
        / experiment / case
    )

    print("\n" + "=" * 65)
    print(model)
    print("=" * 65)

    data = json.loads(
        (directory / "asr_transcript.json")
        .read_text(encoding="utf-8")
    )

    print("Transcript keys:", list(data))

    for role, details in data["roles"].items():

        print("\nRole:", role)
        print("Role keys:", list(details))

        for key, value in details.items():
            if isinstance(value, (int, float, bool)):
                print(key, ":", value)

        segments = details.get("segments", [])

        print("Segment count:", len(segments))

        if segments:
            print("Segment keys:", list(segments[0]))

            words = segments[0].get("words", [])

            if words:
                print("Word keys:", list(words[0]))

    for filename in ["doctor_asr.json", "patient_asr.json"]:

        native = json.loads(
            (directory / filename)
            .read_text(encoding="utf-8")
        )

        print("\nFile:", filename)

        if isinstance(native, dict):
            print("Top-level keys:", list(native))

            for key, value in native.items():
                if isinstance(value, (int, float, bool)):
                    print(key, ":", value)

print("\nCOMPUTATIONAL METADATA INSPECTION: COMPLETE")
