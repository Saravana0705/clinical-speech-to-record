# MedASR Development Benchmark Findings

**Date:** 20 December 2026  
**Experiment ID:** `medasr_cpu_fp32_ctc_derived_words_dev_v1`  
**Status:** COMPLETE

## 1. Objective

Investigate whether a medical-domain ASR model provides better transcription performance than the existing Whisper small.en baseline on English clinical conversations from PriMock57.

## 2. Experiment configuration

| Parameter | Configuration |
|---|---|
| Model | google/medasr |
| Model revision | ae1e4845b4b07479735d93e1e591e566435b7104 |
| Parameters | 105,265,408 |
| Device | Kaggle CPU |
| Precision | FP32 |
| Decoding | Greedy CTC |
| Chunk length | 20 seconds |
| Stride length | 2 seconds |
| Batch size | 1 |
| External language model | Not used |
| Word timestamps | Custom CTC frame-span reconstruction |
| Development consultations | 12 |
| Audio recordings | 24 |
| Total audio duration | 3.4084 hours |

The 45 reserved evaluation cases were not accessed for this experiment.

## 3. Technical feasibility

The tested ASR pipeline successfully processed all 24 development recordings.

MedASR did not provide native word timestamps through the tested implementation. Therefore, a custom CTC-based timestamp reconstruction method was implemented to support the existing timestamp-dependent scoring protocol.

Technical validation results:

- All 24 recordings processed successfully.
- All 12 common-format consultation transcripts generated.
- 11,106 derived hypothesis word entries.
- No invalid, overlapping, non-monotonic, out-of-bounds or zero-duration timestamps.
- Exact native transcript reconstruction verified for all 24 recordings.
- Repeat inference consistency verified for four recordings.

## 4. Development benchmark results

| Metric | Whisper small.en | MedASR |
|---|---:|---:|
| Primary WER | 13.11% | 47.38% |
| Primary CER | 8.80% | 34.95% |
| Full-transcript WER | 16.22% | 51.85% |
| Full-transcript CER | 11.29% | 38.89% |

The primary evaluation used 9,893 reference words, while the supplementary full-transcript evaluation used 16,446 reference words.

Compared with Whisper small.en, MedASR produced:

- 34.27 percentage points higher primary WER.
- 26.15 percentage points higher primary CER.
- 35.63 percentage points higher full-transcript WER.
- 27.60 percentage points higher full-transcript CER.

Historical baseline scoring was successfully reproduced for all 24 recordings.

## 5. Computational performance

| Metric | Result |
|---|---:|
| Total audio duration | 12,270.18 seconds |
| Inference runtime | 817.72 seconds |
| Execution wall time | 819.53 seconds |
| Real-time factor | 0.0666 |
| Processing speed | 15.01 times real time |

The tested model demonstrated fast CPU inference. However, computational efficiency did not compensate for its poor transcription accuracy in this experiment.

## 6. Timestamp quality

Although structural timestamp validation passed, timestamp quality remained a concern.

- Long-duration word spans exceeding two seconds: 129.
- Percentage of affected word entries: 1.16%.
- Recordings containing long-span warnings: 24/24.
- Maximum derived word duration: 133.68 seconds.

These unusually long word spans reduce confidence in the reconstructed timestamps and may affect timestamp-dependent evaluation and downstream conversation reconstruction.

The poorer supplementary full-transcript scores also indicate that timestamp-related problems alone cannot explain the observed performance difference.

## 7. Research findings

- Specialisation in the medical domain does not necessarily guarantee better performance on clinical dialogue.
- The tested MedASR configuration performed considerably worse than the general-purpose Whisper small.en baseline on both evaluation policies.
- Deletion errors were the largest component of MedASR's word errors under both scoring policies.
- Custom CTC-derived timestamps were structurally valid but showed substantial quality limitations.
- Model selection must consider recognition accuracy, timestamp reliability and computational performance together.

## 8. Limitations

- Only greedy CTC decoding was evaluated.
- External language model-assisted decoding was not investigated.
- Word timestamps were reconstructed rather than provided natively.
- Long-duration timestamp anomalies were retained without arbitrary correction.
- Clinical terminology accuracy was not evaluated separately.
- Original development prediction files were lost following Kaggle session expiry.
- Recovered aggregate results matched historical results, but byte-identical reproduction of the lost predictions cannot be established.

These findings apply only to the tested model configuration and dataset.

## 9. Model selection decision

Retain MedASR in the development benchmark comparison as a medical-domain ASR candidate.

Do not advance the tested configuration to:

- Reserved evaluation.
- Downstream SOAP note generation.
- Final ASR–LLM pipeline selection.

## 10. Evidence and reproducibility

Executed notebook:

`notebooks/Kaggle_ASR_MedASR_Development_V1_Executed.ipynb`

Evidence directory:

`results/asr/medasr_development_evidence_v1/`

Original evidence archive:

`results/asr/archives/medasr_development_evidence_v1_COMPLETE.zip`

Local evidence integrity verification:

- Archive SHA256 verification: PASS.
- Extracted evidence files verified: 136/136.
- Missing or unexpected evidence files: 0.
- Validation errors: 0.