# TranscribePsy2 Development Benchmark Findings

**Date:** 21 December 2026  
**Experiment ID:** `transcribepsy2_0_6b_gpu_fp32_chunked_words_dev_v1`  
**Status:** COMPLETE

## 1. Objective

Evaluate TranscribePsy2 0.6B on English clinical conversations from PriMock57 and compare its transcription accuracy and technical feasibility against the existing ASR development benchmark configurations.

## 2. Experimental configuration

| Parameter | Configuration |
|---|---|
| Model | qvac/TranscribePsy2-0.6B |
| Revision | 262713ce81f8284619a16847a53c98554b07ee4c |
| Parameters | 627,020,944 |
| Architecture | FastConformer encoder and TDT decoder |
| Framework | NeMo 3.0.0 |
| PyTorch | 2.11.0+cu130 |
| GPU | NVIDIA Tesla T4 |
| Precision | FP32 |
| Decoding | greedy_batch |
| Clean mode | Disabled |
| Core chunk duration | 180 seconds |
| Left/right context | Up to 10 seconds each |
| Word timestamps | Native |
| Boundary selection | Word midpoint |
| Consultations | 12 |
| Recordings | 24 |
| Total audio duration | 3.4084 hours |

Reserved evaluation cases were not used.

## 3. Technical feasibility

The short-clip experiment successfully generated native word timestamps. Repeat inference produced identical text and word timestamps.

Repeated long-audio inference in a single notebook process caused Kaggle kernel crashes. The execution method was changed to isolated Python subprocesses, processing one chunk per subprocess.

Exact prediction equivalence between the original and isolated execution approaches was verified on one previously completed long chunk.

All 80 development chunks were completed, including 16 reused feasibility chunks verified against the original evidence manifest.

## 4. Development benchmark results

| Metric | Whisper small.en | TranscribePsy2 |
|---|---:|---:|
| Primary WER | 13.11% | 6.44% |
| Primary CER | 8.80% | 4.39% |
| Full-transcript WER | 16.22% | 9.32% |
| Full-transcript CER | 11.29% | 6.71% |

Primary evaluation:

- Reference words: 9,893.
- Substitutions: 325.
- Deletions: 116.
- Insertions: 196.
- Total word errors: 637.
- Reference characters: 38,874.
- Character errors: 1,705.

The primary WER improved by 6.67 percentage points, corresponding to approximately 50.89% relative error reduction compared with Whisper small.en.

## 5. Computational performance

- Development execution wall time for the remaining 64 chunks: 3,632.70 seconds.
- Recorded inference time across all 80 chunks: 1,059.66 seconds.
- Peak allocated GPU memory: 3.99 GiB.
- Retained hypothesis word entries: 16,735.

Isolated execution incurred repeated model-loading overhead. Recorded inference time combines warm and cold-start measurements and should not be treated as a directly comparable deployment speed benchmark.

## 6. Timestamp quality

All 24 recordings passed structural validation.

| Warning category | Count |
|---|---:|
| Invalid timestamps | 0 |
| Out-of-bounds timestamps | 0 |
| Non-monotonic timestamps | 0 |
| Zero-duration timestamps | 5 |
| Overlapping timestamps | 4 |
| Word spans exceeding two seconds | 2 |

Native text reconstruction was verified for all 80 chunks.

The researcher listened to six targeted development anomaly windows on 21 December 2026. No obvious duplicate words or excessive word durations were identified during listening.

Automated timestamp warnings were retained. No timestamp or recognition corrections were applied.

The manual review was completed after the final evidence archive was generated; this document records the subsequent observations while preserving the original archive unchanged.

## 7. Research findings

- TranscribePsy2 substantially outperformed the Whisper small.en baseline under both evaluation policies.
- It achieved low deletion errors compared with the baseline.
- Native timestamps were successfully obtained for long clinical conversations through chunked inference.
- The model currently ranks second by primary WER among the eight tested ASR configurations.
- Technical execution reliability and model-loading overhead must be considered separately from transcription accuracy.

## 8. Limitations

- NeMo 3.0.0 was used instead of the model authors' tested version 2.7.2.
- Only greedy decoding was evaluated.
- Beam-search decoding was not investigated.
- Single-process execution experienced kernel crashes.
- Isolated subprocess execution introduced additional overhead.
- Sixteen feasibility chunks were reused rather than rerun.
- Timestamp anomalies were retained.
- Clinical terminology accuracy was not separately measured.
- Common-format synthetic segments are intended for scoring only.

## 9. Preliminary model selection decision

Retain TranscribePsy2 0.6B as a competitive ASR candidate for further consideration.

Final advancement to reserved evaluation and downstream SOAP generation will be decided after completing the broader ASR comparison, including the selected commercial API candidates.

## 10. Evidence

Executed notebook:

`notebooks/Kaggle_ASR_TranscribePsy2_Development_V1_Executed.ipynb`

Evidence directory:

`results/asr/transcribepsy2_development_evidence_v1/`

Final evidence archive:

`results/asr/archives/transcribepsy2_development_evidence_v1_COMPLETE.zip`

Archive SHA256:

`e661dc4a72c06e20ec484aa9f100e57ca67dda671ea17a989edd6a9cfb91fffb`

All 206 archived evidence files were independently verified against the final manifest.