# Omi medical ASR development evaluation V1

## Experiment identity

- Date: 25 December 2026
- External framework: Omi Health medical-STT-eval
- Repository: https://github.com/Omi-Health/medical-STT-eval
- Revision: 00cf1f0530bb5f917c69b9edcc371a08aa433dc3
- Profile: omi-medical-asr-en-reference-v1
- Profile SHA256:
  7615e97c3e9a4ebd1c08790c77e6346b7cea015008e590bd044674642e5c1073
- Development consultations: 12
- Role-separated recordings: 24
- ASR configurations: 10
- Recording evaluations: 240
- Reserved evaluation cases accessed: No
- Repeated ASR inference: No
- Modified transcripts: 0
- Excluded recordings: 0

## Motivation

Evaluate medical transcription using an externally published
scoring implementation, in addition to the project's historical
WER/CER and supplementary clinical recognition metrics.

## Evaluation methodology

- Preserve original stored ASR output and reference order.
- Remove known non-lexical reference annotation markers.
- Use the unchanged official Omi normalization and scoring rules.
- Freeze a common reference board for all configurations.
- Validate original transcript identities and SHA256 hashes.
- Reproduce all 240 historical lexical edit-count comparisons.
- Validate official scoring against synthetic control examples.
- Verify zero headline errors for reference identity predictions.
- Compare exact counts from both official scoring interfaces.
- Reproduce the original official leaderboard numerically.

## Reference denominators

- General words: 16474
- Medical-term occurrences: 797
- Named-drug occurrences: 42
- Scored medication quantities: 10
- Negation cues: 80

The reference audit separately identified seven dose mentions
and one drug-bound dose. These audit inventories must not be
treated as interchangeable with the headline medication-quantity
metric denominator.

## Results

| Model | WER % | M-WER % | Drug errors % | Quantity errors % |
|---|---:|---:|---:|---:|
| Cohere Transcribe 2.0 | 6.9686 | 5.7716 | 40.4762 | 10 |
| TranscribePsy2 0.6B | 8.0005 | 7.5282 | 64.2857 | 20 |
| Qwen3-ASR 1.7B | 9.0324 | 5.8971 | 35.7143 | 10 |
| Cohere Nano | 9.1477 | 6.7754 | 47.6190 | 10 |
| Canary-Qwen 2.5B | 10.7806 | 6.5245 | 45.2381 | 10 |
| Parakeet TDT 0.6B v2 | 10.7928 | 7.5282 | 59.5238 | 10 |
| Whisper large-v3 | 11.0234 | 6.6499 | 45.2381 | 10 |
| Whisper small.en | 11.9400 | 8.9084 | 50.0000 | 10 |
| Granite TurboCTC 470M | 12.6077 | 9.5358 | 61.9048 | 30 |
| MedASR | 56.5619 | 27.2271 | 54.7619 | 20 |

## Principal findings

- Cohere Transcribe 2.0 has the lowest WER and M-WER.
- Qwen3-ASR has the lowest named-drug error rate.
- Cohere and Qwen3-ASR differ by one medical-term error.
- TranscribePsy2 has strong lexical performance but substantial
  scorer-detected drug omissions.
- Drug omissions dominate the named-drug error counts.
- MedASR performs poorly on the tested conversational dataset.
- Seven configurations tie at one medication-quantity error.
- Relative to Whisper small.en, Cohere reduces general word
  errors by 41.64% and medical-term errors by 35.21%.

## Limitations

- Omi is a vendor-maintained external benchmark framework.
- Its clinical vocabulary has finite coverage.
- Its output does not constitute clinical safety validation.
- Named-drug errors include added mentions.
- Medication omissions can reflect recognition or matching errors.
- Medication-quantity results have a very small denominator.
- Unverifiable medication quantities are reported separately.
- Negation cues do not establish correct semantic scope.
- Role-separated development recordings are not directly
  comparable to external single-stream benchmark results.
- Different normalization explains differences between
  historical WER and Omi WER.
- These are descriptive development results, not final held-out
  evaluation results or evidence of statistical superiority.

## Decision

Retain Omi WER, M-WER and medication diagnostics as externally
defined evaluation measures.

Retain the original WER/CER, CSRA and vocabulary-constrained
medical-term results as separately labelled evidence.

Continue with MedCAT ontology-based clinical concept extraction,
subject to model access and extraction quality validation.

## Evidence

- results/evaluation/asr_omi_medical_comparison_v1/
- detailed_v1/omi_medical_model_summary.csv
- detailed_v1/omi_medical_per_recording.csv
- detailed_v1/omi_detailed_verification_v1.json
- Figures O01-O04
- src/prepare_asr_omi_medical_evaluation_v1.py
- src/evaluate_asr_omi_medical_comparison_v1.py
- src/plot_asr_omi_medical_comparison_v1.py