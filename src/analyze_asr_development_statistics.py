import csv
import json
import random
import statistics
import math
from pathlib import Path

root = Path(
    "results/evaluation/asr_open_model_comparison_v1"
)

with (root / "per_consultation_comparison.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

models = {}

for row in rows:
    models.setdefault(row["model"], {})[
        row["case_id"]
    ] = row

baseline_name = "B0_Whisper_small_en"
baseline = models[baseline_name]

cases = sorted(baseline)

assert len(cases) == 12
assert len(models) == 4
assert len(rows) == 48

for model, records in models.items():
    assert set(records) == set(cases)

    for case in cases:
        assert int(records[case]["reference_words"]) == (
            int(baseline[case]["reference_words"])
        )

def pooled(records, sample):
    errors = sum(
        int(records[c]["word_errors"])
        for c in sample
    )
    words = sum(
        int(records[c]["reference_words"])
        for c in sample
    )
    return 100 * errors / words

def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)

    return (
        values[low]
        + (values[high] - values[low])
        * (position - low)
    )

seed = 20261217
iterations = 10000

rng = random.Random(seed)

samples = [
    rng.choices(cases, k=len(cases))
    for _ in range(iterations)
]

results = []

for model, records in models.items():

    values = [
        float(records[c]["wer_pct"])
        for c in cases
    ]

    differences = [
        int(baseline[c]["word_errors"])
        - int(records[c]["word_errors"])
        for c in cases
    ]

    wins = sum(d > 0 for d in differences)
    ties = sum(d == 0 for d in differences)
    losses = sum(d < 0 for d in differences)

    pooled_wer = pooled(records, cases)

    improvement = (
        pooled(baseline, cases) - pooled_wer
    )

    bootstrap = [
        pooled(baseline, sample)
        - pooled(records, sample)
        for sample in samples
    ]

    ci_lower = percentile(bootstrap, 0.025)
    ci_upper = percentile(bootstrap, 0.975)

    result = {
        "model": model,
        "consultations": len(cases),
        "pooled_wer_pct": pooled_wer,
        "macro_wer_pct": statistics.mean(values),
        "median_wer_pct": statistics.median(values),
        "sample_sd_wer_pp": statistics.stdev(values),
        "minimum_wer_pct": min(values),
        "maximum_wer_pct": max(values),
        "wins_vs_baseline": wins,
        "ties_vs_baseline": ties,
        "losses_vs_baseline": losses,
        "pooled_wer_improvement_pp": improvement,
        "bootstrap_ci_lower_pp": ci_lower,
        "bootstrap_ci_upper_pp": ci_upper
    }

    results.append(result)

    print("\n" + "=" * 65)
    print(model)
    print("=" * 65)

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    if model != baseline_name:
        if ci_lower > 0:
            print("95% CI entirely above zero")
        elif ci_upper < 0:
            print("95% CI entirely below zero")
        else:
            print("95% CI includes zero")

csv_path = root / "statistical_comparison.csv"
json_path = root / "statistical_comparison.json"

assert not csv_path.exists(), csv_path
assert not json_path.exists(), json_path

with csv_path.open(
    "x", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

with json_path.open("x", encoding="utf-8") as f:
    json.dump({
        "method": "paired consultation bootstrap",
        "seed": seed,
        "iterations": iterations,
        "confidence_level": 0.95,
        "interval_method": "percentile",
        "baseline": baseline_name,
        "resampling_unit": "consultation",
        "positive_improvement_means":
            "lower WER than baseline",
        "results": results
    }, f, indent=2)

print("\nSTATISTICAL COMPARISON: PASS")
print("CSV:", csv_path)
print("JSON:", json_path)
