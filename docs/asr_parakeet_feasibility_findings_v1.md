# Parakeet ASR - GPU Feasibility and Chunked Inference Findings

- **Date:** 2026-12-15
- **Stage:** Development benchmark preparation
- **Task:** 1.9.3 – Parakeet development benchmark
- **Status:** Feasibility investigation completed; full development benchmark pending

## 1. Objective

The objective of this investigation was to determine whether NVIDIA Parakeet TDT 0.6B v2 could process the complete PriMock57 development subset using the available Kaggle GPU resources.

The earlier full-length smoke experiment successfully processed both speaker recordings of `day1_consultation08`. However, the development subset contains longer recordings that may exceed the available GPU memory.

The investigation focused on:

- GPU memory requirements for longer recordings.
- Alternative inference configurations.
- Timestamp preservation during chunked inference.
- Impact of chunking on transcription accuracy.
- Clinical information preservation.
- Selection of a feasible configuration for the development benchmark.

## 2. Dataset Scope

| Parameter | Value |
|---|---|
| Dataset | PriMock57 |
| Development consultations | 12 |
| Development speaker recordings | 24 |
| Combined development audio duration | 3.408 hours |
| Smoke consultation | day1_consultation08 |
| Smoke recording duration per speaker | 466.20 seconds |
| Longest development recording | 858.24 seconds |
| Longest recording case | day1_consultation07 |
| Reserved evaluation consultations | 45 |

The existing development split was retained without modification. No reserved evaluation recordings were transcribed or scored during this investigation.

## 3. Model and Execution Environment

| Parameter | Value |
|---|---|
| Model | nvidia/parakeet-tdt-0.6b-v2 |
| Model revision | c00e38779b028d48624b08ab3d9909952db43901 |
| Model framework | NVIDIA NeMo |
| NeMo version | 3.0.0 |
| PyTorch version | 2.11.0+cu130 |
| CUDA runtime | 13.0 |
| Execution platform | Kaggle |
| GPU | NVIDIA Tesla T4 |
| Available GPU memory | Approximately 14.56 GiB |
| Visible GPUs | 1 |
| Batch size | 1 |
| Word timestamps | Enabled |
| Segment timestamps | Enabled |
| JiWER version | 4.0.0 |

The model revision and evaluation methodology were retained from the original Parakeet smoke experiment.

Although the Kaggle environment contained two Tesla T4 GPUs, the inference configuration used a single GPU.

Dependency conflicts reported by pip check were preserved as environment evidence. The required model imports, GPU availability and baseline scoring checks passed.

## 4. Full-Length Inference Investigation

### 4.1 Full-Length FP32

The original development runner attempted to transcribe complete speaker recordings using FP32 precision without external chunking.

The first development recording had a duration of 858.24 seconds.

Inference failed with a CUDA out-of-memory error.

Observed memory information:

| Parameter | Value |
|---|---:|
| GPU capacity | 14.56 GiB |
| Available memory at failure | 3.96 GiB |
| Additional allocation requested | 6.86 GiB |

The recording could not be processed using the existing full-length FP32 configuration.

No completed development transcription was produced by this attempt.

### 4.2 Full-Length AMP FP16

Automatic mixed precision was investigated as a possible method to reduce GPU memory requirements while retaining full-length inference.

The same long recording was used for the feasibility test.

The model parameters remained in FP32, with FP16 automatic mixed precision applied during inference.

Inference again failed with a CUDA out-of-memory error.

| Parameter | Value |
|---|---:|
| GPU capacity | 14.56 GiB |
| Available memory at failure | 2.32 GiB |
| Additional allocation requested | 3.43 GiB |

Reduced precision alone was therefore insufficient to process the longest development recording using the tested configuration.

### 4.3 Decision

Full-length FP32 and AMP FP16 inference were discontinued for the current hardware configuration.

This decision was based on computational feasibility rather than transcription accuracy.

The model itself was retained for further investigation using shorter audio chunks.

## 5. Chunk-Based Inference Approach

### 5.1 Chunk Configuration

The following overlapping chunk configuration was introduced:

| Parameter | Value |
|---|---|
| Precision | FP32 |
| Core chunk duration | 180 seconds |
| Additional context | 10 seconds on each side |
| Maximum chunk duration | 200 seconds |
| Batch size | 1 |
| External chunking | Enabled |
| Word timestamps | Enabled |
| Reconstruction method | Word midpoint ownership |

Adjacent chunks include overlapping audio context to reduce the risk of losing words near chunk boundaries.

The chunk duration and overlap were selected as practical engineering parameters for the available GPU resources. They were not established through systematic hyperparameter optimization.

### 5.2 Initial Chunk Feasibility Test

Two overlapping chunks were extracted from the longest development recording.

| Metric | Chunk 1 | Chunk 2 |
|---|---:|---:|
| Audio duration | 190 seconds | 200 seconds |
| Inference duration | 14.28 seconds | 13.91 seconds |
| Peak allocated GPU memory | 3.75 GiB | 3.89 GiB |
| Native words | 203 | 199 |
| Invalid word timestamps | 0 | 0 |

Both chunks were successfully processed using FP32 precision.

The reconstructed output contained 348 retained words.

No invalid timestamps, nonmonotonic timestamps, overlapping word pairs or zero-duration words were identified in the reconstructed output.

A manual listening check was also performed around the first chunk boundary.

### 5.3 Reconstruction Method

Native word timestamps are initially relative to the corresponding audio chunk.

The chunk start offset is added to each word timestamp to obtain recording-level timestamps.

Each word is assigned to a core chunk based on its global midpoint.

For adjacent chunks, half-open core intervals are used to prevent retaining the same midpoint in multiple chunks. The final recording endpoint is handled separately.

Words belonging only to overlapping context are excluded from the reconstructed output.

This method preserves recording-level timestamps without applying text-based duplicate removal or automatic transcription correction.

## 6. Chunked Smoke Experiment

The original smoke consultation, `day1_consultation08`, was selected to compare the chunked configuration against the earlier full-length Parakeet experiment.

Each speaker recording was divided into three chunks.

| Chunk | Audio interval (seconds) | Core interval (seconds) |
|---|---|---|
| 1 | 0–190 | 0–180 |
| 2 | 170–370 | 180–360 |
| 3 | 350–466.20 | 360–466.20 |

The complete smoke experiment contained six chunks across the doctor and patient recordings.

| Parameter | Value |
|---|---:|
| Original combined audio duration | 932.40 seconds |
| Combined processed chunk duration | 1012.40 seconds |
| Additional overlapping audio | 80 seconds |
| Additional processing duration due to overlap | 8.58% |

## 7. CUDA Execution Stability

### 7.1 Shared-Model Execution Failure

The initial chunked smoke runner loaded the model once and processed multiple chunks within the same subprocess.

The first two doctor chunks were completed successfully.

During the third doctor chunk, inference failed with a CUDA illegal memory access error.

The exact cause of the CUDA failure was not established.

The error may be related to model reuse or CUDA execution state, but this was not independently confirmed.

### 7.2 Isolated Subprocess Recovery

The remaining four chunks were processed using separate subprocesses.

Each subprocess:

- Loaded the same pinned model revision.
- Used FP32 precision.
- Processed one audio chunk.
- Saved the native transcription and timestamp output.
- Released its execution resources when completed.

All four remaining chunks were successfully processed.

The two previously completed native chunk outputs were retained.

### 7.3 Decision

The proposed development runner will use isolated subprocess execution for every chunk to reduce the risk associated with the observed shared-model execution failure.

The complete smoke experiment used a mixed execution lifecycle. Therefore, its inference timing should not be directly compared with uniformly executed model benchmarks.

The isolated-subprocess approach still requires validation across the complete development subset.

## 8. Reconstruction and Technical Validation

All six native chunk outputs were reconstructed into recording-level word sequences.

| Metric | Doctor | Patient | Total |
|---|---:|---:|---:|
| Native words | 907 | 259 | 1166 |
| Retained words | 840 | 245 | 1085 |
| Excluded context words | 67 | 14 | 81 |
| Invalid timestamps | 0 | 0 | 0 |
| Nonmonotonic timestamps | 0 | 0 | 0 |
| Overlapping word pairs | 0 | 0 | 0 |
| Zero-duration words | 0 | 0 | 0 |

Manual listening checks were performed around the 180-second and 360-second boundaries for both speakers.

All four boundary listening checks passed without detecting missing words in the reviewed intervals.

These checks were limited to selected boundary intervals and do not establish complete transcription accuracy.

The reconstructed output was converted into a scorer-compatible format.

Audio SHA256 verification passed for both speaker recordings.

The smoke scoring adapter used one synthetic segment per speaker for evaluation purposes. This representation is not intended for chronological conversation reconstruction or downstream SOAP generation.

## 9. Evaluation Methodology

The existing development evaluation methodology was retained.

The same reference transcript, uncertainty exclusion intervals, normalization rules and word-level scoring procedure were used.

Character error rate was calculated after removing whitespace from the normalized reference and hypothesis texts.

An initial CER calculation incorrectly included whitespace. This discrepancy was identified through baseline reproduction and corrected before accepting the final results.

Baseline reproduction checks confirmed:

- Reference words: 745.
- Substitutions: 46.
- Deletions: 67.
- Insertions: 12.
- Total word errors: 125.
- Reference characters excluding whitespace: 2997.
- Total character errors: 297.
- WER: 16.78%.
- CER: 9.91%.

Reference consistency and uncertainty exclusion consistency checks passed.

No changes were made to the original evaluation policy.

## 10. Transcription Accuracy Results

### 10.1 Pooled Results

| Configuration | WER (%) | CER (%) | S | D | I | Word errors |
|---|---:|---:|---:|---:|---:|---:|
| Whisper small.en baseline | 16.78 | 9.91 | 46 | 67 | 12 | 125 |
| Parakeet full-length FP32 | 13.56 | 8.01 | 32 | 46 | 23 | 101 |
| Parakeet chunked FP32 | 15.57 | 9.38 | 30 | 65 | 21 | 116 |

Compared with full-length Parakeet:

- WER increased by approximately 2.01 percentage points.
- CER increased by approximately 1.37 percentage points.
- Substitutions decreased by 2.
- Deletions increased by 19.
- Insertions decreased by 2.
- Total word errors increased by 15.

Compared with the Whisper small.en baseline, chunked Parakeet produced nine fewer word errors, corresponding to a relative WER reduction of 7.2%.

### 10.2 Speaker-Level WER

| Configuration | Doctor WER (%) | Patient WER (%) |
|---|---:|---:|
| Whisper small.en baseline | 14.70 | 22.99 |
| Parakeet full-length FP32 | 10.93 | 21.39 |
| Parakeet chunked FP32 | 11.47 | 27.81 |

The doctor recording contributed three additional word errors compared with full-length Parakeet.

The patient recording contributed twelve additional word errors, accounting for 80% of the observed increase in total word errors.

The chunked configuration therefore showed a greater accuracy degradation for patient speech in this consultation.

Further evaluation is required to determine whether this pattern occurs consistently across other consultations.

## 11. Computational Feasibility Results

| Metric | Full-length smoke | Chunked smoke |
|---|---:|---:|
| Peak allocated GPU memory | 10.06 GiB | 3.92 GiB |
| Original combined audio duration | 932.40 seconds | 932.40 seconds |
| Processed audio duration | 932.40 seconds | 1012.40 seconds |
| Recorded inference duration | 58.58 seconds | 69.10 seconds |

The observed peak allocated GPU memory decreased by approximately 61%.

The chunked smoke experiment recorded:

- Maximum allocated GPU memory: approximately 3.92 GiB.
- Maximum reserved GPU memory: approximately 4.28 GiB.
- Total recorded inference duration: approximately 69.10 seconds.
- Processed-audio real-time factor: approximately 0.0683.
- Original-audio real-time factor: approximately 0.0741.

The inference duration excludes the complete overhead of repeated subprocess creation and model loading.

Due to the mixed execution lifecycle and recovery procedure, the recorded inference durations are descriptive observations rather than directly comparable performance measurements.

## 12. Preliminary Clinical Error Inspection

Previously reviewed clinical phrases were inspected in the reconstructed chunked transcription.

| Clinical information | Full-length Parakeet | Chunked Parakeet | Observation |
|---|---|---|---|
| Passing urine | Incorrect | Incorrect | Error persists |
| Medical history | Incorrect | Incorrect | Error persists |
| Emollients | Incorrect | Correct | Improved |
| Paracetamol | Correct | Correct | Preserved |
| Father's asthma history | Correct | Correct | Preserved |
| Mother's hay fever history | Incorrect | Incorrect | Error persists |
| Smoking status | Incomplete | Incorrect or incomplete | Information not reliably preserved |

The word-level alignment also showed additional errors involving conversational fillers, repeated words, acknowledgements and closing greetings.

These errors contribute to WER but may have less impact on clinical documentation than errors involving symptoms, medications, medical history or negation.

Potentially important errors involving negative responses and unsupported medication-related or temporal words were also observed.

These observations require contextual verification before being classified as confirmed clinical errors.

The preliminary inspection supports the use of clinical information assessment alongside WER and CER when selecting an ASR model for downstream SOAP generation.

## 13. Research Findings

The investigation established the following findings:

1. Successful inference on a shorter smoke recording does not guarantee feasibility for longer development recordings.

2. Full-length FP32 and AMP FP16 inference exceeded the available GPU memory for the longest tested recording.

3. Overlapping audio chunks substantially reduced observed peak allocated GPU memory.

4. Reusing the loaded model across multiple chunks resulted in a CUDA execution failure in the tested implementation.

5. Isolated subprocess execution successfully processed the remaining smoke chunks.

6. Word midpoint ownership produced valid recording-level timestamps in the reviewed reconstruction.

7. Chunked Parakeet showed higher WER and CER than full-length Parakeet on the smoke consultation.

8. The observed accuracy degradation was greater for patient speech than doctor speech.

9. Some clinically relevant terms were preserved or improved, while other clinical transcription errors remained.

10. Computational feasibility and clinical information preservation should be considered alongside transcription accuracy during model selection.

## 14. Research Decision

| Configuration | Decision |
|---|---|
| Full-length FP32 | Discontinue on current hardware |
| Full-length AMP FP16 | Discontinue on current hardware |
| Chunked FP32 with shared-model execution | Discontinue current implementation |
| Chunked FP32 with isolated subprocess execution | Retain for development benchmarking |

Parakeet TDT 0.6B v2 will remain a candidate for the comparative development benchmark.

The proposed experiment identifier is:

`parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3`

The proposed development configuration will use:

- The same pinned model revision.
- FP32 precision.
- One Tesla T4 GPU.
- A 180-second core chunk duration.
- Ten seconds of additional context on each side.
- Isolated subprocess execution for every chunk.
- Per-chunk checkpointing.
- Word midpoint ownership.
- Recording-level timestamp reconstruction.
- Chronological segment generation for downstream processing.
- The existing WER and CER evaluation methodology.

All 12 development consultations will be evaluated before making a final model selection decision.

The complete development benchmark has not yet been executed using this configuration.

## 15. Limitations

- Accuracy comparisons are based on one smoke consultation.
- The longest-recording feasibility probe processed selected chunks rather than the complete recording.
- The exact cause of the CUDA illegal memory access error remains unconfirmed.
- The smoke experiment used mixed process lifecycles.
- Inference timing is not directly comparable across configurations.
- Chunk duration and overlap were not systematically optimized.
- Additional transcription errors cannot all be attributed specifically to chunk boundaries.
- Manual listening checks covered selected intervals only.
- Clinical error inspection was preliminary and was not an independent clinical validation.
- Environment dependency conflicts were recorded but not fully resolved.
- The proposed uniform isolated-subprocess configuration requires full development validation.
- No final ASR model selection has been made.

## 16. Reproducibility and Evidence

### 16.1 Executed Notebook

`notebooks/Kaggle_ASR_Parakeet_Development_V1_Executed.ipynb`

The executed notebook preserves the feasibility investigation, failed execution attempts, corrective experiments, reconstruction checks and final smoke evaluation.

It is retained locally as investigation evidence rather than as a clean development execution notebook.

### 16.2 Chunked Smoke Evidence Archive

`results/asr/archives/parakeet_fp32_chunked_smoke_v1_COMPLETE.zip`

SHA256:

`7ca5549375221184515ec950ea009badc7f2aa7af17dc7f17210b628d529a3d8`

Extracted evidence:

`results/asr/parakeet_fp32_chunked_smoke_v1/`

The archive contains native chunk outputs, reconstruction results, inference scripts, boundary review results, scorer-compatible input and final smoke evaluation results.

### 16.3 Supplementary Feasibility Evidence Archive

`results/asr/archives/parakeet_feasibility_evidence_v1.zip`

SHA256:

`bdbbd7c28cfd9ca9c177bbee5d72387c198866021cae7d5254f545078bd97376`

Extracted evidence:

`results/asr/parakeet_feasibility_evidence_v1/`

The archive contains environment information, runtime configuration, feasibility scripts, native chunk outputs and reconstruction probe results.

### 16.4 Evaluation Script

`src/evaluate_asr_development.py`

SHA256:

`ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22`

### 16.5 Evidence Storage Verification

Both evidence archives were downloaded from Kaggle and extracted locally.

Local SHA256 verification matched the previously recorded archive hashes.

Both archives are excluded from Git through the existing results directory exclusion.

The executed notebook is retained locally and has not been committed pending sensitive output review.

## 17. Next Steps

1. Implement the Parakeet chunked development runner V3.
2. Validate chunk generation and timestamp reconstruction locally.
3. Validate checkpointing and isolated subprocess execution.
4. Implement chronological segment generation suitable for downstream SOAP processing.
5. Verify baseline scoring reproduction.
6. Commit the development runner and configuration.
7. Execute the complete 12-case development benchmark on Kaggle.
8. Validate and archive the completed results.
9. Compare Parakeet against the other shortlisted ASR models.
10. Include clinical information preservation in the final ASR model selection process.