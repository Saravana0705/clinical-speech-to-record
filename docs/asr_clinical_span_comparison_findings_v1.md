# Clinical ASR span recognition - development findings

Date: 25 December 2026

Task: Z.16

Purpose: Private technical research record.

## 1. Evaluation scope

- Dataset: PriMock57 development split.
- Three consultations selected by reference utterance count.
- Selected cases: day1_consultation07,
  day2_consultation07 and day3_consultation06.
- Six role-separated recordings.
- 357 of 1506 development reference utterances reviewed.
- 253 clinical spans across 12 information categories.
- 70 human-approved reference annotation changes.
- Ten previously benchmarked ASR configurations.
- 2530 model-span evaluations.
- 4647 normalized full-reference words in the subset.
- Historical edit-count regression: 60/60 PASS.
- No reserved evaluation cases used.
- No new ASR inference required.

The other nine development consultations were not
clinically annotated as part of this bounded evaluation.

## 2. Metric

Clinical Span Recognition Accuracy (CSRA) is a
project-defined reference-span exact recognition metric.

Full role-specific reference and hypothesis texts are
normalized using the historical scoring rules.

A span is counted as correct when every reference token
in that span is aligned as equal and no insertion occurs
strictly inside the span.

Boundary insertions are not attributed to the span.

CSRA is calculated as correct spans divided by total
annotated spans, multiplied by 100.

It is not a semantic correctness metric, a hallucination
rate, or a published medical concept WER metric.

Medical-term precision, recall and F1 remain separate
evaluation requirements.

## 3. Quantitative results

WER and CSRA below are calculated on the identical
three-consultation subset.

| Model | Subset WER (%) | CSRA (%) | Correct spans |
|---|---:|---:|---:|
| O18_Cohere_Transcribe_2 | 10.2862 | 81.4229 | 206/253 |
| TranscribePsy2_0_6B | 11.0179 | 79.0514 | 200/253 |
| O19_Cohere_Nano | 15.6445 | 77.0751 | 195/253 |
| Canary_Qwen_2_5B | 14.7837 | 72.7273 | 184/253 |
| O3_Qwen3_ASR_1_7B | 14.4609 | 71.1462 | 180/253 |
| O1_Whisper_large_v3 | 18.9800 | 69.9605 | 177/253 |
| O2_Parakeet | 19.0445 | 66.4032 | 168/253 |
| B0_Whisper_small_en | 19.8838 | 64.0316 | 162/253 |
| Granite_TurboCTC_470M | 22.4661 | 61.2648 | 155/253 |
| MedASR | 63.4818 | 30.0395 | 76/253 |

## 4. Research observations

- Cohere Transcribe 2 achieved the highest observed
  subset lexical and clinical recognition scores.
- Clinical recognition improved from 162/253 baseline
  spans to 206/253, an increase of 44 spans or 17.39
  percentage points.
- Incorrect spans decreased from 91 to 47.
- Cohere Nano ranked fifth in subset WER but third
  in CSRA.
- Qwen3-ASR ranked third in subset WER but fifth
  in CSRA.
- TranscribePsy2 achieved 19/21 condition spans and
  20/26 procedure spans, exceeding the overall leader
  in those categories.
- Cohere Transcribe 2 achieved 12/13 medication spans,
  15/18 negation spans and 7/8 allergy spans.
- Patient CSRA improved from 51.33% for the baseline
  to 82.30% for Cohere Transcribe 2.

These are descriptive development findings, rather
than independent clinical validation or proof of
statistical superiority between the leading models.

## 5. Targeted qualitative review

Six selected spans were compared across the three
leading configurations and the historical baseline.

Selection prioritized recognition failures within
each selected category. Dosage was an exact-match
control category; the reviewed example was frequency.

The resulting 24 comparison rows underwent a manual
review and six human-approved classification changes
with AI-assisted adjudication.

Final classifications:

- EXACT_MATCH: 4.
- MEANING_PRESERVED: 18.
- MEANING_CHANGED: 2.

Observed error types included symptom omission,
incorrect clinical wording, and harmless spelling
or grammatical differences.

A correctly recognized frequency expression could
coexist with an incorrectly recognized medication
name elsewhere in the surrounding context.

The original human review was retained separately.
No reference text, ASR hypothesis or quantitative
CSRA result was changed by this qualitative review.

These targeted examples were deliberately selected
and must not be interpreted as population-wide
semantic error rates.

## 6. Limitations

- Three consultations are a bounded development subset.
- Clinical annotations are human-reviewed research
  annotations, not independently validated by clinicians.
- Selection was based on utterance counts, not random
  representative sampling.
- Category sample sizes vary substantially.
- Dosage contains only two spans and measurement three.
- Exact matching penalizes some harmless wording
  variations and does not establish semantic accuracy.
- Span-level matches do not guarantee surrounding
  clinical information is correct.
- Separate recording tracks provide known speaker roles
  and do not establish diarization accuracy.

## 7. Provisional selection decision

Retain Cohere Transcribe 2, TranscribePsy2 and
Cohere Nano as the competitive open-model shortlist.

Retain Whisper small.en as the historical baseline.

Do not conduct additional open-model lexical
benchmarking at this stage.

Final ASR selection remains subject to deployment
considerations, speaker attribution, eligible API
comparison and protocol freezing.

## 8. Reproducibility and evidence

Scripts:

- src/prepare_asr_clinical_reference_review_v1.py
- src/freeze_asr_clinical_reference_v1.py
- src/evaluate_asr_clinical_spans_v1.py
- src/plot_asr_clinical_comparison_v1.py

The matched-subset comparison, targeted review worksheet
generation and final adjudication were also executed
through recorded PowerShell/Python commands.

Preserve their terminal evidence with the experiment.

Reference evidence:

- results/evaluation/asr_clinical_reference_review_v1/

Evaluation evidence:

- results/evaluation/asr_clinical_span_comparison_v1/
- clinical_span_evaluation.json
- clinical_span_per_item.csv
- clinical_span_model_summary.csv
- clinical_span_category_summary.csv
- clinical_span_speaker_summary.csv
- clinical_span_consultation_summary.csv
- historical_scoring_regression.csv
- lexical_vs_clinical_comparison_v1.csv
- clinical_error_review_v1.csv
- clinical_error_review_adjudicated_v1.csv

Frozen reference SHA256:

72311168522b3145c4fc364514a31b7a6fb61cb4adc82e00e57a41be50323eae

Adjudicated review SHA256:

5164543817f74d4b8b0ab69762e684655bceabbd71f7221a1cd4f5ec575fac8b

Charts:

- C01_clinical_span_recognition
- C02_wer_vs_csra
- C03_clinical_category_heatmap

Each chart is available in PNG and SVG formats.

## 9. Next action

Resume clinical JSON and SOAP generation using the
existing November implementation and evidence.

Continue local/API LLM benchmark preparation and
prototype integration without waiting for every
remaining ASR investigation.

Z.17 speaker attribution and Z.18 final selection
remain pending.
