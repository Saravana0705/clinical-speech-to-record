# Azure ASR Development Benchmark Findings - V1

Date: 2026-12-27

## Experiment

- Experiment ID: azure_mai_transcribe_2_5_eu_dev_v1
- Requested model: MAI-Transcribe-2.5
- Provider: Microsoft Azure Speech
- Resource region: North Europe
- API version: 2025-10-15
- Development consultations: 12
- Role-separated recordings: 24
- Total audio seconds: 12270.18
- Total audio hours: 3.4084
- Reserved evaluation consultations used: 0

The requested model identity and version were not returned
in the native responses. The requested configuration is
therefore distinguished from independently verified model
identity and version.

## Technical results

| Metric | Result |
| --- | ---: |
| Completed recordings | 24/24 |
| Validated native responses | 24/24 |
| Parser regressions | 24/24 |
| Generated words | 16770 |
| Generated phrases | 328 |
| Total request runtime seconds | 376.519 |
| Pooled real-time factor | 0.030686 |
| Processing speed relative to real time | 32.59 |
| Invalid timestamps | 0 |
| Non-monotonic starts | 0 |
| Out-of-bounds timestamps | 0 |
| Zero-duration words | 0 |
| Adjacent word overlaps | 0 |
| Estimated cost USD | 0.3408 |

Actual billed cost has not been reconciled.

No timestamp anomalies were detected by the implemented
structural checks. This does not establish acoustic alignment
accuracy or clinical correctness.

## Lexical and medical results

| Metric | Azure result | Rank among 12 |
| --- | ---: | ---: |
| Project-normalized WER | 9.3214% | Joint 2 |
| Project-normalized CER | 6.6225% | 2 |
| Omi WER | 7.2903% | 2 |
| Omi medical WER | 3.8896% | 1 |
| Omi named-drug error rate | 23.8095% | 1 |
| Omi medication-quantity error rate | 10.0000% | Joint 1 |

Omi reference denominators and Azure error counts:

- General word errors: 1201/16474
- Medical word errors: 31/797
- Named-drug errors: 10/42
- Medication-quantity errors: 1/10

## Reproducibility

- Historical lexical model regressions: 11/11 PASS
- Historical Omi model regressions: 11/11 PASS
- Historical Omi recording regressions: 264/264 PASS
- Combined Omi recording evaluations: 288
- Official scoring interfaces agree: True
- Shared reference denominators: PASS
- Frozen reference board: PASS
- Additional inference during evaluation: False

Official Omi scorer revision:

00cf1f0530bb5f917c69b9edcc371a08aa433dc3

Frozen Azure prediction SHA256:

493ca04841cafdb66425f85cfcaf35f5182b48b50c6c92a1327bbb2d652b4986

## Comparative observations

Cohere Transcribe 2.0 retains the lowest conventional
project-normalized WER and CER and Omi WER.

Azure achieves the lowest observed Omi medical-word
and named-drug error rates among the twelve evaluated
configurations.

Compared with Deepgram, Azure reduces medical-word
errors from 43 to 31 and named-drug errors from 14 to 10.

Azure and TranscribePsy2 achieve identical project-normalized
WER on the development dataset but substantially different
named-drug error rates.

These observations support the use of clinically focused
evaluation metrics alongside conventional lexical measures.

## Limitations

- Development dataset only.
- Automated medical scoring.
- Limited named-drug and medication-quantity denominators.
- No statistical superiority established.
- No clinical safety or deployment-readiness claim.
- Requested Azure model identity and version not independently
  confirmed by returned model metadata.
- Actual API billing has not been reconciled.
- Provider account-specific contractual applicability has not
  been independently verified.
- Structural timestamp validation is not acoustic validation.

## Research decision

Retain Azure as a strong provisional commercial ASR candidate
for subsequent downstream SOAP and FHIR pipeline consideration.

Do not finalize model selection until the remaining planned
development comparisons and evaluation requirements have
been considered.

The 45 reserved evaluation consultations remain untouched.

## Implementation

- src/run_asr_azure_development_v1.py
- src/evaluate_asr_combined_lexical_v2.py
- src/evaluate_asr_omi_medical_comparison_v3.py
- src/plot_asr_combined_comparison_v3.py

## Local evidence

- results/asr/azure_mai_transcribe_2_5_eu_dev_v1/
- results/evaluation/asr_azure_development_v1/
- results/evaluation/asr_omi_medical_comparison_v3/

Native responses, audio, transcript outputs, API credentials
and other protected local evidence must not be added to Git.
