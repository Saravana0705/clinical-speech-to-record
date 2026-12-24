# Canary 1B V2 - ASR Feasibility Findings

**Date:** 24 December 2026  
**Discovery ID:** O28  
**Experiment ID:** `canary_1b_v2_gpu_fp32_feasibility_v1`

## 1. Investigation objective

Investigate whether Canary 1B V2 provides sufficient transcription accuracy, resource efficiency and timestamp reliability to justify inclusion in the complete clinical ASR development benchmark.

The investigation used a bounded feasibility approach to avoid delaying subsequent thesis activities.

## 2. Model and execution configuration

| Property | Value |
|---|---|
| Model | nvidia/canary-1b-v2 |
| Revision | d455706339a6b32e1aa40f82c713a482a0c938e2 |
| Licence | CC-BY-4.0 |
| Framework | NVIDIA NeMo |
| NeMo version | 3.1.0 |
| PyTorch version | 2.11.0+cu130 |
| Device | Single Tesla T4 within dual-T4 session |
| Inference precision | FP32 |
| Reported parameter count | 962,155,520 |
| Checkpoint size | 6,358,958,080 bytes |
| Word timestamps | Native model-supported timestamps |
| Batch size | 1 |

Published checkpoint SHA256 verification passed.

An initial incorrect ASRModel import path was corrected without reinstalling NeMo or changing the checkpoint.

## 3. Dataset and evaluation scope

The verified development bundle contained 12 consultations and 24 recordings.

The feasibility evaluation used the shortest and longest development consultations:

- day3_consultation06
- day1_consultation07

Both doctor and patient recordings were processed separately.

Four full recordings were evaluated, representing 2,173.68 seconds of audio.

No reserved evaluation consultations were used.

## 4. Technical feasibility

- Model loading: PASS.
- Short-audio inference: PASS.
- Full-recording structural validation: 4/4 PASS.
- Native word timestamp availability: PASS.
- Timed-word text consistency with full transcription: 4/4 PASS.
- Maximum recorded GPU allocation: 8.2313 GiB.
- Total full-recording inference time: 123.2253 seconds.
- Pooled real-time factor: 0.05669.

The initial smoke inference took 56.09 seconds for 30 seconds of audio. This measurement is preserved separately and may include initialization overhead.

Runtime comparisons remain descriptive because hardware and measurement boundaries differ across experiments.

## 5. Timestamp quality

Across the four complete recordings:

| Metric | Count |
|---|---:|
| Timed words | 3051 |
| Invalid timestamps | 0 |
| Out-of-bounds timestamps | 0 |
| Non-monotonic timestamps | 0 |
| Overlapping consecutive words | 0 |
| Zero-duration words | 113 |
| Words exceeding two seconds | 2 |

Zero-duration timestamps represented approximately 3.70% of timed words.

Structural timestamp validity does not establish independent temporal alignment accuracy.

## 6. Quantitative competitiveness

The candidate was compared against ten previously benchmarked configurations using identical recordings and the frozen supplementary full-transcript evaluation policy.

| Model | WER (%) | CER (%) |
|---|---:|---:|
| Cohere Transcribe 2.0 | 10.6873 | 8.0999 |
| TranscribePsy2 0.6B | 11.8074 | 8.8717 |
| Canary-Qwen 2.5B | 14.9561 | 11.2588 |
| Qwen3-ASR 1.7B | 15.5011 | 10.8530 |
| Cohere Nano | 18.0139 | 15.1575 |
| Parakeet TDT 0.6B v2 | 19.4066 | 14.8313 |
| Whisper small.en | 19.5580 | 14.6961 |
| Whisper large-v3 | 20.1938 | 15.7463 |
| Canary 1B V2 | 22.5250 | 17.1229 |
| Granite TurboCTC 470M | 23.9177 | 18.2050 |
| MedASR | 68.2713 | 56.7632 |

The predefined accuracy threshold was the third-best existing configuration's pooled WER plus two percentage points.

- Third-best existing WER: 14.9561%.
- Maximum acceptable WER: 16.9561%.
- Canary 1B V2 WER: 22.5250%.
- Difference above threshold: 5.5689 percentage points.
- Ranking: ninth of eleven configurations.
- Accuracy gate: FAIL.

These results apply only to the four-recording feasibility subset. They must not be presented as complete development benchmark results.

## 7. Qualitative findings

The short-audio listening review identified reasonable transcription quality and approximate timestamp alignment.

Four targeted anomaly intervals were subsequently reviewed.

Three anomalies were accepted as reasonably consistent with the audio.

One confirmed unsupported repetition anomaly occurred in day1_consultation07, patient recording, at approximately 80.72–106.64 seconds.

The model generated 53 consecutive occurrences of "yeah". Manual listening identified approximately 7–10 occurrences alongside other words and silence.

The estimated spoken repetition count is qualitative rather than an independently annotated exact count.

The original model transcription was retained without manual corrections.

This finding demonstrates that structurally valid word timestamps do not guarantee faithful transcription.

## 8. Research decision

Do not advance the tested Canary 1B V2 configuration to the full 12-consultation development benchmark.

The decision is supported by:

- Failure of the predefined WER competitiveness criterion.
- Confirmed unsupported repetitive generation.
- No demonstrated clinical recognition advantage sufficient to override the accuracy criterion.
- Availability of more competitive configurations.
- Remaining thesis implementation requirements and resource constraints.

This decision applies to the tested configuration and feasibility subset, not to all possible Canary 1B V2 implementations.

## 9. Evidence and reproducibility

Archive:

`results/asr/archives/canary_v2_feasibility_evidence_v1_COMPLETE.zip`

Archive SHA256:

`f011ca6200283f07ebca7a528481d36934aeccfd7f9ee33ebade6a7436362edf`

Extracted evidence:

`results/asr/canary_v2_feasibility_evidence_v1/`

Executed notebook:

`notebooks/Kaggle_ASR_Canary_1B_V2_Feasibility_V1_Executed.ipynb`

Notebook SHA256:

`303635d82b01dfe54bfc647d54df83f27668889a61f9489043b806505955197e`

Evaluation results:

`results/evaluation/asr_canary_v2_feasibility_v1/canary_v2_feasibility_scores_v1.json`

Manual review:

`results/asr/canary_v2_feasibility_local_review_v1/manual_anomaly_review_v1.json`

All 13 archive payload files passed integrity verification.

## 10. Final status

- Technical feasibility: PASS.
- Quantitative competitiveness: FAIL.
- Long-audio qualitative review: FAIL.
- Full development benchmark: NOT PERFORMED.
- Reserved evaluation cases used: NO.
- Further experiments under this configuration: NOT PLANNED.
- Investigation status: COMPLETE.