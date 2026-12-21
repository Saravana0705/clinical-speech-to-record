# Granite Speech 5.0 TurboCTC - Development Findings V1

## 1. Experiment details

- Date: 21 December 2026
- Discovery candidate: O21
- Model: ibm-granite/granite-speech-5.0-470m-turboctc
- Model revision: b8e0718e5b6d70b2e079add8a07c7689c95b89f1
- Licence: Apache-2.0
- Experiment ID: granite_turboctc_cpu_fp32_chunked_ctc_words_dev_v1
- Execution environment: Kaggle CPU
- Computation: FP32
- PyTorch: 2.11.0+cpu
- Transformers: 5.20.2 for completed development execution
- Development consultations: 12
- Recordings: 24
- Reserved evaluation consultations used: 0

## 2. Selection rationale

Granite TurboCTC was investigated as a recent, lightweight CTC-based ASR alternative. Its relatively small parameter count and CPU execution feasibility are relevant to resource-constrained clinical speech processing.

## 3. Feasibility investigation

Short-audio inference was successful using the Transformers ASR pipeline.

The native word-timestamp request failed with a TypeError. An alternative audio.cpp backend was investigated, but the verified v0.9.6 binary required GLIBC 2.43, which was unavailable in the Kaggle environment.

CTC-derived word reconstruction was subsequently implemented using an 80 ms frame duration. Decoded text consistency and timestamp structural validation were checked before long-audio inference.

Configuration:

- Chunk duration: 30 seconds
- Chunk overlap: 4 seconds
- Stride: 26 seconds
- Boundary policy: word midpoint ownership
- Timestamp correction offset: 0 seconds

## 4. Corrective implementation

A no-speech control token was initially retained as lexical text during word reconstruction. The implementation was corrected by replacing the control-token frames with CTC blank frames while preserving their time positions.

The previous successful smoke test and the previously failing chunk passed regression validation. Six development chunks contained corrected no-speech token frames.

The complete development execution reused 99 compatible chunk checkpoints.

## 5. Development execution statistics

| Metric | Result |
|---|---:|
| Consultations | 12 |
| Recordings | 24 |
| Development chunks | 478 |
| Reused chunks | 99 |
| Audio duration | 12,270.18 seconds |
| Aggregate inference time | 1,691.64 seconds |
| Real-time factor | 0.1379 |
| Generated word entries | 14,893 |
| Invalid timestamps | 0 |
| Overlapping word pairs | 1 |
| Words longer than two seconds | 1 |
| Single-frame words | 12,527 |
| Single-frame percentage | 84.11% |

Inference time excludes model loading and other notebook overhead.

## 6. Manual timestamp review

The initial qualitative smoke review identified an apparent timestamp shift. The shift was not reproduced during the subsequent boundary listening review.

The development anomaly review confirmed one duplicate word at a chunk boundary in day2_consultation08, doctor recording.

A numerical sequence with a derived duration of 2.32 seconds was investigated in day5_consultation02, patient recording. The numbers were heard, but the audio volume was low and the speech was unclear. Exact timestamp accuracy remains unconfirmed.

Original model-generated transcripts were preserved without manual correction.

Timestamp quality assessment: REVIEW.

CTC emission spans should not be interpreted as precise full spoken-word durations.

## 7. Development evaluation results

| Evaluation policy | Baseline WER | Granite WER | Baseline CER | Granite CER |
|---|---:|---:|---:|---:|
| Primary interval-restricted | 13.1103% | 13.4944% | 8.8002% | 8.8234% |
| Supplementary full-transcript | 16.2228% | 17.0862% | 11.2938% | 11.8905% |

Historical baseline regression: 24/24 PASS.

Primary reference denominators: 9,893 words and 38,874 characters.

Full-transcript denominators: 16,446 words and 64,522 characters.

## 8. Speaker-specific findings

| Speaker | Baseline primary WER | Granite primary WER | Baseline full WER | Granite full WER |
|---|---:|---:|---:|---:|
| Doctor | 9.1417% | 8.9115% | 12.7810% | 12.7608% |
| Patient | 19.4437% | 20.8082% | 21.3938% | 23.5849% |

Granite slightly improves doctor transcription accuracy but performs worse on patient recordings. The higher pooled WER is primarily associated with increased deletion errors.

The consequences for clinical facts, medical terminology and downstream SOAP generation have not yet been established.

## 9. Research decision

Retain the tested Granite TurboCTC configuration in the expanded ASR development benchmark.

Do not prioritize it for final pipeline selection at this stage because stronger lexical accuracy has been observed with other tested configurations, and the CTC-derived timestamps have important limitations.

The model remains a potential resource-efficient CPU alternative. No general conclusion about other Granite model variants is made.

This decision is provisional and based exclusively on development evidence.

## 10. Evidence and reproducibility

- Notebook: notebooks/Kaggle_ASR_Granite_TurboCTC_Development_V1_Executed.ipynb
- Archive: results/asr/archives/granite_turboctc_development_execution_v1_COMPLETE.zip
- Archive SHA256: f8cd9bbf2810b008b6e587420dd8b01dc155c79dd2e15416def0a3c0743694fa
- Notebook SHA256: 52d3cd83e95723e1d109e97e9938a2727719c690a354b85be124b4ecd449535d
- Historical feasibility evidence: results/asr/granite_turboctc_pre_restart_evidence_v1/
- Development evidence: results/asr/granite_turboctc_development_execution_v1/
- Manifest evidence files: 533
- Local evidence validation errors: 0
- Manual review: results/asr/granite_turboctc_local_review_v1/granite_manual_anomaly_review_v1.json
- Scoring script: src/evaluate_asr_granite_development_v1.py
- Score report: results/evaluation/granite_turboctc_development_v1/granite_development_scores_v1.json

The executed notebook preserves the original exploratory execution history. A clean reproducible version would need to place the no-speech correction before development inference if this configuration is selected for future evaluation.

## 11. Completion status

Development execution: PASS.

Local evidence verification: PASS.

Development scoring: PASS.

Timestamp quality: REVIEW.

Z.12: COMPLETE.

Next task: Z.13 - VibeVoice-ASR feasibility investigation.