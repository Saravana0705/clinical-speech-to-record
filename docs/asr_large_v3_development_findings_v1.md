# Whisper Large-v3 - Development Benchmark Findings V1

**Experiment date:** 15 December 2026  
**Experiment ID:** large_v3_gpu_fp16_words_dev_v1  
**Status:** Technically validated; clinical error assessment pending.

## 1. Objective

Evaluate Whisper large-v3 across the complete 12-case PriMock57 development subset and compare its performance against the existing Whisper small.en CPU baseline.

The objective is to determine whether large-v3 provides improved transcription accuracy and is a suitable candidate for downstream SOAP note generation.

## 2. Dataset scope

- Dataset: PriMock57.
- Development consultations: 12.
- Doctor recordings: 12.
- Patient recordings: 12.
- Total recordings: 24.
- Combined audio duration: 12,270.18 seconds.
- Reference words included in scoring: 9,893.
- Reserved evaluation consultations: 45, excluded from this experiment.

The existing clear-interval scoring policy was retained to ensure consistency with the baseline.

## 3. Experimental configuration

| Parameter | Value |
|---|---|
| Model | Systran/faster-whisper-large-v3 |
| Model revision | edaa852ec7e145841d8ffdb056a99866b5f0a478 |
| Execution platform | Kaggle |
| GPU | NVIDIA Tesla T4 |
| Precision | FP16 |
| Language | English |
| Beam size | 5 |
| Temperature | 0.0 |
| VAD | Enabled |
| Minimum silence duration | 500 ms |
| Previous-text conditioning | Disabled |
| Word timestamps | Enabled |
| Initial prompt | None |
| Speaker identification | Audio filename |
| faster-whisper | 1.2.1 |
| CTranslate2 | 4.8.2 |
| jiwer | 4.0.0 |
| Python | 3.13.16 |

Previous-text conditioning was disabled based on the earlier corrective smoke experiment, which identified repetitive transcription behaviour when this setting was enabled.

## 4. Execution and reproducibility

The development input bundle was verified using the saved manifest and SHA256 hashes.

An initial execution failed because the runner attempted to iterate over the baseline report dictionary instead of its per_speaker records.

The extraction logic was corrected, and the failed execution evidence was preserved. The corrected runner successfully reproduced the existing baseline word-error counts and normalized scoring texts before performing inference.

All 24 recordings were subsequently transcribed. Final technical validation passed for all 12 consultations.

Relevant Git commits:

- da8c140 — Development benchmark input export.
- bb99f13 — Initial large-v3 development runner.
- 3aec019 — Baseline speaker record extraction correction.

Completed archive SHA256:

a0fa7ab47c06cc682fa40ca7b5cfa13a09ae4e5524103a7c05ec743d6b6ec01d

Executed runner SHA256:

615c2b07c84f4dce97fc8acace7b69e9dd27a75174e4d95051add434032a5002

## 5. Overall transcription accuracy

| Metric | Small.en baseline | Large-v3 |
|---|---:|---:|
| Reference words | 9,893 | 9,893 |
| Substitutions | 356 | 374 |
| Deletions | 875 | 670 |
| Insertions | 66 | 209 |
| Total word errors | 1,297 | 1,253 |
| WER | 13.11% | 12.67% |
| CER | 8.80% | 8.84% |

Large-v3 achieved an absolute WER reduction of approximately 0.44 percentage points and a relative WER reduction of 3.39%.

Deletions decreased by 205 errors (23.43%). However, insertions increased by 143 errors (216.67%), and substitutions increased by 18 errors.

CER increased slightly despite the improvement in WER.

## 6. Case-level results

| Consultation | Small.en WER | Large-v3 WER |
|---|---:|---:|
| day1_consultation07 | 15.44% | 24.71% |
| day1_consultation08 | 16.78% | 14.63% |
| day1_consultation09 | 20.35% | 14.06% |
| day2_consultation07 | 19.45% | 14.88% |
| day2_consultation08 | 13.73% | 12.72% |
| day3_consultation04 | 15.56% | 17.84% |
| day3_consultation06 | 12.62% | 13.95% |
| day4_consultation02 | 7.40% | 9.25% |
| day4_consultation04 | 11.49% | 10.00% |
| day5_consultation02 | 7.71% | 7.14% |
| day5_consultation06 | 13.80% | 11.64% |
| day5_consultation08 | 6.28% | 7.29% |

Large-v3 improved WER in seven consultations and produced higher WER in five consultations.

The largest regression occurred in day1_consultation07. This case requires targeted error analysis to identify the reasons for the increased WER.

## 7. Computational performance

| Metric | Result |
|---|---:|
| Combined audio duration | 12,270.18 seconds |
| Total inference runtime | 486.86 seconds |
| Real-time factor | 0.0397 |
| Processing speed | Approximately 25.2 times real time |

The reported inference runtime excludes dependency installation, model download, model loading and final evaluation.

These results demonstrate the technical feasibility of processing the development dataset using the available Kaggle GPU resources.

## 8. Timestamp quality

- Total native word entries: 15,412.
- Zero-duration word entries: 27.
- Zero-duration word percentage: approximately 0.175%.

Timestamp quality remains relevant for clear-interval scoring and chronological reconstruction of the consultation.

## 9. Research findings

1. Large-v3 provides a modest improvement in pooled WER compared with the existing baseline.
2. The reduction in deletions indicates fewer reference words were omitted within the scored intervals.
3. The substantial increase in insertions requires further investigation because additional unsupported information could affect downstream clinical documentation.
4. Lower WER does not automatically establish better clinical transcription accuracy.
5. Performance improvements are not consistent across all consultations.
6. The GPU configuration provides practical batch-processing performance.

## 10. Limitations

- Approximately 40.46% of annotated speaker time is excluded under the existing clear-interval scoring policy.
- Clinical terminology, negation, dosage and hallucination errors have not yet been systematically assessed.
- The compared configurations differ in model size, hardware, precision and previous-text conditioning.
- The observed performance difference cannot be attributed solely to model size.
- Statistical significance of the WER improvement has not been established.
- The experiment uses separate doctor and patient recordings and does not evaluate speaker diarization.
- The reserved evaluation subset has not been used in this experiment.

## 11. Research decision

Retain Whisper large-v3 as a candidate for the comparative ASR benchmark.

Do not select large-v3 as the final ASR model based solely on the current WER improvement.

Complete the remaining shortlisted ASR development benchmarks and conduct a consistent clinical error assessment before selecting the final open-model and commercial API configurations.

## 12. Evidence locations

- results/asr/large_v3_gpu_fp16_words_dev_v1/
- results/asr/archives/large_v3_gpu_fp16_words_dev_v1_COMPLETE.zip
- results/asr/archives/large_v3_development_execution_evidence_v1.zip
- results/asr/archives/run_asr_large_v3_development_executed_v1.py
- notebooks/Kaggle_ASR_Large_V3_Development_V1_Executed.ipynb
- src/run_asr_large_v3_development.py