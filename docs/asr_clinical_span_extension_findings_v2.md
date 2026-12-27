# Extended Clinical ASR Development Evaluation - V2

Date: 2026-12-27

## Objective

Extend the previously completed ten-model clinical span
recognition evaluation with two commercial ASR configurations:

- Deepgram Nova-3 Medical
- Azure MAI-Transcribe-2.5 (requested model)

## Evaluation scope

- Dataset: PriMock57
- Development consultations: 12
- Full development recordings per model: 24
- Clinical subset consultations: 3
- Clinical subset recordings per model: 6
- Frozen clinical reference spans: 253
- Clinical information categories: 12
- Models evaluated: 12
- Clinical span evaluations: 3036
- Historical span evaluations preserved: 2530
- Additional commercial span evaluations: 506

The existing human-reviewed clinical reference board and
lexical alignment methodology were preserved.

No additional reference annotations were introduced.

No reserved evaluation cases were used.

## Clinical span recognition results

| Model | Correct spans | CSRA (%) | Subset WER (%) |
| --- | ---: | ---: | ---: |
| Cohere Transcribe 2.0 | 206/253 | 81.42 | 10.29 |
| TranscribePsy2 0.6B | 200/253 | 79.05 | 11.02 |
| Azure MAI-Transcribe-2.5 | 198/253 | 78.26 | 12.01 |
| Cohere Nano | 195/253 | 77.08 | 15.64 |
| Deepgram Nova-3 Medical | 187/253 | 73.91 | 15.47 |
| Canary-Qwen 2.5B | 184/253 | 72.73 | 14.78 |
| Qwen3-ASR 1.7B | 180/253 | 71.15 | 14.46 |
| Whisper large-v3 | 177/253 | 69.96 | 18.98 |
| Parakeet TDT 0.6B v2 | 168/253 | 66.40 | 19.04 |
| Whisper small.en | 162/253 | 64.03 | 19.88 |
| Granite TurboCTC 470M | 155/253 | 61.26 | 22.47 |
| MedASR | 76/253 | 30.04 | 63.48 |

All subset WER calculations use 4647 reference words
across the same six role-separated recordings.

## Commercial model observations

Azure achieved 198 correct spans compared with
187 for Deepgram.

Azure ranked third and Deepgram ranked fifth in CSRA.

Azure achieved the lowest observed Omi medical WER
and named-drug error rate among the 12 tested configurations.

Deepgram achieved 92 percent recognition in the
medication category and 90 percent in the duration category.

These category results have small denominators:
13 medication spans and 10 duration spans.

## Error characteristics

| Error characteristic | Azure | Deepgram |
| --- | ---: | ---: |
| Incorrect clinical spans | 55 | 66 |
| Substitution-affected spans | 44 | 36 |
| Deletion-affected spans | 17 | 37 |
| Internal insertion-affected spans | 10 | 7 |

Error characteristics can overlap within an individual span.
Their counts must not be added as mutually exclusive errors.

## Cross-metric observations

Cohere Transcribe 2.0 achieved the lowest project WER,
project CER and Omi WER, together with the highest CSRA.

Azure achieved the lowest Omi medical WER and
named-drug error rate.

TranscribePsy2 achieved the second-highest CSRA despite
having the highest observed Omi named-drug error rate.

The results demonstrate that model rankings depend on
the selected evaluation methodology and information category.

No single configuration is best across every metric.

## Limitations

CSRA measures exact lexical recognition of selected
reference spans, not independent clinical correctness,
semantic equivalence or clinical safety.

The clinical subset contains only three consultations.

The measurement category contains three spans and
the dosage category contains two spans.

The Omi named-drug reference denominator is 42.
The Omi medication-quantity reference denominator is 10.

The full development metrics and subset metrics must
remain distinguishable.

All comparisons are descriptive development findings.
Statistical significance has not been established.

Final model selection and reserved evaluation remain pending.

## Reproducible implementation

- src/evaluate_asr_clinical_spans_v2.py
- src/plot_asr_clinical_comparison_v2.py
- src/consolidate_asr_clinical_comparison_v2.py

## Evidence directory

results/evaluation/asr_clinical_span_comparison_v2/

Principal outputs:

- clinical_span_per_item.csv
- clinical_span_model_summary.csv
- clinical_span_category_summary.csv
- commercial_subset_lexical_per_recording.csv
- lexical_vs_clinical_comparison_v2.csv
- asr_integrated_development_summary_v1.csv
- clinical_span_evaluation.json

Visualizations:

- C01_clinical_span_recognition
- C02_wer_vs_csra
- C03_clinical_category_heatmap

All three visualizations were generated in PNG and SVG
and visually reviewed.

The evaluation was performed offline using preserved
ASR predictions. No additional inference or API
requests were required.

## Development-stage conclusion

The clinical comparison has been expanded from ten
to twelve ASR configurations.

Cohere Transcribe 2.0 and Azure MAI-Transcribe-2.5
are leading candidates for subsequent model selection.

Other selection factors include timestamp usability,
deployment feasibility, computational requirements,
provider data handling and cost.

The final ASR shortlist has not yet been frozen.
The 45 reserved evaluation consultations remain untouched.
