
# Qwen3-ASR Development Benchmark - Findings V1

## 1. Document Information

- Project: Clinical Speech to Structured Medical Records
- Dataset: PriMock57
- Benchmark stage: Development
- Task: 1.9.4 — Qwen3-ASR Development Benchmark
- Experiment date: 2026-12-16
- Documentation date: 2026-12-17
- Status: Development experiments completed
- Final ASR model selection: Pending
- Document purpose: Internal research and reproducibility reference

---

## 2. Research Objective

The objective of this experiment was to evaluate Qwen3-ASR as an alternative to the existing Whisper-based ASR configurations for clinical consultation transcription.

Two model sizes were investigated:

- Qwen3-ASR-1.7B
- Qwen3-ASR-0.6B

The investigation focused on:

1. Transcription accuracy on clinical consultations.
2. Word Error Rate (WER) and Character Error Rate (CER).
3. Substitution, deletion and insertion error distributions.
4. Computational feasibility on the available Kaggle GPU.
5. Word timestamp reliability.
6. Compatibility with the existing common ASR evaluation methodology.
7. Suitability for subsequent clinical error assessment and downstream SOAP note generation.

The objective was not to select a model solely on the basis of its general ASR benchmark performance or model size.

---

## 3. Dataset and Evaluation Scope

### 3.1 Dataset

The experiments used the PriMock57 dataset.

The existing development and reserved evaluation split was preserved.

| Dataset subset | Consultations | Audio recordings |
|---|---:|---:|
| Development | 12 | 24 |
| Reserved evaluation | 45 | 90 |
| Total | 57 | 114 |

The five pilot consultations form a subset of the 12 development consultations.

Only the development recordings were used for the experiments described in this document.

The 45 reserved evaluation consultations were not transcribed or used for model selection.

### 3.2 Development Consultations

The development cases were:

- day1_consultation07
- day1_consultation08
- day1_consultation09
- day2_consultation07
- day2_consultation08
- day3_consultation04
- day3_consultation06
- day4_consultation02
- day4_consultation04
- day5_consultation02
- day5_consultation06
- day5_consultation08

Each consultation contains separate doctor and patient audio recordings.

The speaker roles were obtained from the existing dataset audio channels. Automatic speaker diarization was not performed.

### 3.3 Audio Duration

| Metric | Value |
|---|---:|
| Development consultations | 12 |
| Audio recordings | 24 |
| Combined audio duration | 12,270.18 seconds |
| Combined audio duration | 204.503 minutes |
| Combined audio duration | 3.408383 hours |

The combined audio duration represents the sum of the separate doctor and patient recordings rather than the elapsed duration of the consultations.

---

## 4. Model Selection and Research Motivation

Qwen3-ASR was included in the development benchmark as an alternative open-weight ASR model family.

The model family was investigated because of:

- Competitive performance reported in external ASR evaluations.
- Availability of multiple model sizes.
- Availability of a dedicated forced-alignment model.
- Support for timestamp generation.
- Potential feasibility on the available Kaggle GPU resources.
- Potential applicability to clinical conversation transcription.

Both model sizes were retained for investigation following the initial smoke experiments.

The smaller model was investigated to determine whether reduced computational requirements could be achieved without unacceptable transcription or timestamp quality degradation.

External benchmark results were used to motivate model investigation, not as a substitute for evaluation on the project's development dataset.

---

## 5. Experimental Configuration

### 5.1 Model Revisions

| Component | Model identifier |
|---|---|
| Larger ASR model | Qwen/Qwen3-ASR-1.7B |
| Smaller ASR model | Qwen/Qwen3-ASR-0.6B |
| Forced aligner | Qwen/Qwen3-ForcedAligner-0.6B |

Pinned model revisions:

Qwen3-ASR-1.7B:

    7278e1e70fe206f11671096ffdd38061171dd6e5

Qwen3-ASR-0.6B:

    5eb144179a02acc5e5ba31e748d22b0cf3e303b0

Qwen3-ForcedAligner-0.6B:

    c7cbfc2048c462b0d63a45797104fc9db3ad62b7

### 5.2 Execution Environment

| Parameter | Configuration |
|---|---|
| Execution platform | Kaggle |
| GPU | NVIDIA Tesla T4 |
| GPU usage | Single GPU |
| Precision | FP16 |
| Batch size | 1 |
| Language | English |
| Context prompt | Empty |
| Maximum new tokens | 4096 |
| Timestamp generation | Enabled |
| Speaker role source | Existing audio channels |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| qwen-asr | 0.0.6 |
| transformers | 4.57.6 |
| accelerate | 1.12.0 |
| huggingface-hub | 0.36.2 |
| tokenizers | 0.22.2 |

The V1 and V2 experiments supplied complete individual speaker recordings to the Qwen ASR toolkit without additional external chunking.

Internal audio processing performed by the toolkit was retained.

The V3 experiment introduced controlled external chunking for the 0.6B model.

---

## 6. Previous Smoke Experiment Results

The initial smoke experiment used:

    day1_consultation08

Both the doctor and patient recordings were processed.

### 6.1 Smoke Accuracy Comparison

| Model configuration | WER (%) | CER (%) |
|---|---:|---:|
| Whisper small.en CPU INT8 | 16.7785 | 9.9099 |
| Whisper large-v3 corrective configuration | 14.6309 | 8.54 |
| Parakeet TDT 0.6B V2 full-length FP32 | 13.5570 | 8.0080 |
| Qwen3-ASR 1.7B FP16 | 16.9128 | 9.9766 |
| Qwen3-ASR 0.6B FP16 | 19.1946 | 11.6783 |

These results represent one consultation only.

No model was excluded solely because of its smoke-test WER or CER.

### 6.2 Timestamp Observations

| Model | Timestamp items | Zero-duration items |
|---|---:|---:|
| Qwen3-ASR 1.7B | 1,087 | 155 |
| Qwen3-ASR 0.6B | 1,104 | 154 |

Zero-duration timestamp items were retained and documented.

The smoke experiments did not identify backward timestamp movements or out-of-bounds timestamps.

However, the relatively high number of zero-duration timestamp items indicated a potential limitation requiring further investigation.

Both model sizes were therefore retained for development-stage feasibility testing.

---

## 7. Common Evaluation Methodology

The existing common ASR development evaluation implementation was retained:

    src/evaluate_asr_development.py

Normalized SHA256:

    ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22

The normalization used for this hash comparison converts CRLF line endings to LF.

The existing evaluation methodology includes:

- Reference transcript normalization.
- Hypothesis transcript normalization.
- Exclusion of uncertainty-tagged reference intervals.
- Timestamp-based exclusion of hypothesis words.
- Word-level error calculation.
- Character-level error calculation.
- Separate doctor and patient scoring.
- Pooled development-set scoring.

The primary WER calculation is:

    WER = (Substitutions + Deletions + Insertions)
          / Number of reference words

The common scorer was not modified to accommodate Qwen-specific output differences.

Model-specific conversion and reconciliation were implemented separately.

This separation was maintained to reduce the risk of introducing model-specific scoring advantages.

### 7.1 Evaluation Coverage Limitation

The existing primary evaluation protocol excludes approximately 40.46% of annotated speaker time in the development dataset.

This exclusion is associated with uncertainty-tagged reference intervals.

The reported WER and CER therefore represent performance under the clear-interval evaluation protocol rather than accuracy across every spoken portion of the recordings.

Timestamp reliability is particularly important because hypothesis word timestamps determine whether individual words are included in or excluded from scoring.

---

## 8. Development Experiment V1

### 8.1 Objective

The V1 experiment attempted to process the complete development recordings using the original Qwen ASR conversion and validation implementation.

Experiment identifiers:

    qwen3_asr_1_7b_gpu_fp16_words_dev_v1

    qwen3_asr_0_6b_gpu_fp16_words_dev_v1

### 8.2 Longest Recording Feasibility Test

The initial feasibility test used the longest development recording:

    day1_consultation07 — doctor

| Metric | Value |
|---|---:|
| Original recording duration | 858.24 seconds |
| Qwen 1.7B inference time | 90.704 seconds |
| Real-time factor | Approximately 0.1057 |
| Execution outcome | Successful |

The successful processing of the longest recording demonstrated initial computational feasibility for the 1.7B model.

### 8.3 Transcript Reconciliation Failure

During the subsequent full development run, the patient recording failed the transcript reconciliation validation.

The reported error was:

    Normalized transcript changed

The failure was investigated by preserving and examining the native Qwen ASR output.

The diagnostic investigation identified a mismatch between the raw transcript token boundaries and the separately returned timestamp items.

In the affected recording:

- The normalized raw transcript contained 1,609 words.
- The reconstructed transcript contained 1,610 words.
- Adjacent timestamp items corresponded to a combined token in the raw transcript.

The failure was therefore related to transcript reconstruction and token-boundary reconciliation.

It was not caused by GPU memory exhaustion.

### 8.4 V1 Decision

The V1 experiment was stopped.

A corrective conversion implementation was required before proceeding with the complete development benchmark.

The original V1 source implementation and failure evidence were retained.

---

## 9. Development Experiment V2

### 9.1 Corrective Implementation

The V2 implementation introduced controlled token-boundary reconciliation.

The corrective implementation was designed to:

1. Preserve the native model output.
2. Attempt the original transcript reconciliation procedure.
3. Apply controlled adjacent-item merging when the specific normalization mismatch occurs.
4. Preserve normalized transcript content.
5. Record reconciliation events.
6. Reject unresolved transcript or timestamp inconsistencies.

The correction did not introduce clinical text rewriting, spelling correction or language-model-based transcript enhancement.

### 9.2 Native Output Preservation

The V2 implementation also introduced preservation of native outputs before validation.

This allows failed recordings to be investigated without losing the original model response.

Native outputs were retained separately from validated outputs.

The implementation included checkpoint validation to support controlled recovery and reproducibility.

### 9.3 Regression Validation

Before proceeding with the complete development experiment:

- Synthetic reconciliation tests were completed.
- Historical Qwen 1.7B smoke results were reproduced.
- Historical Qwen 0.6B smoke results were reproduced.
- Existing baseline scores were reproduced.
- Common scorer compatibility was verified.

The corrective implementation preserved the historical smoke-test WER and CER results.

The identified reconciliation event in the diagnostic recording did not change its clear-interval evaluation score.

### 9.4 Experiment Identifiers

    qwen3_asr_1_7b_gpu_fp16_words_dev_v2

    qwen3_asr_0_6b_gpu_fp16_words_dev_v2

---

## 10. Qwen3-ASR 1.7B V2 Development Results

### 10.1 Completion Status

The 1.7B V2 configuration successfully processed all 24 development recordings.

| Verification | Result |
|---|---|
| Development consultations | 12/12 |
| Doctor recordings | 12/12 |
| Patient recordings | 12/12 |
| Native outputs | 24/24 |
| Validated native outputs | 24/24 |
| Development scoring | Completed |
| Completion manifest | Generated |
| Results archive | Generated |
| Overall execution status | PASS |

### 10.2 Pooled Accuracy Results

| Metric | Whisper small.en | Qwen 1.7B V2 |
|---|---:|---:|
| Consultations | 12 | 12 |
| Reference words | 9,893 | 9,893 |
| Substitutions | 356 | 400 |
| Deletions | 875 | 425 |
| Insertions | 66 | 281 |
| Total word errors | 1,297 | 1,106 |
| WER (%) | 13.110280 | 11.179622 |
| CER (%) | 8.800226 | 7.321089 |

### 10.3 Improvement Relative to Baseline

| Metric | Improvement |
|---|---:|
| Reduction in total word errors | 191 |
| Absolute WER reduction | 1.930658 percentage points |
| Relative WER reduction | 14.73% |
| Absolute CER reduction | 1.479138 percentage points |
| Relative CER reduction | 16.81% |

The 1.7B configuration achieved lower pooled WER and CER than the existing Whisper small.en baseline.

These results establish an improvement relative to the baseline under the existing clear-interval evaluation methodology.

They do not independently establish superiority over the other shortlisted ASR models.

---

## 11. Word Error Distribution Analysis

### 11.1 Error Count Differences

| Error type | Baseline | Qwen 1.7B | Difference |
|---|---:|---:|---:|
| Substitutions | 356 | 400 | +44 |
| Deletions | 875 | 425 | -450 |
| Insertions | 66 | 281 | +215 |
| Total | 1,297 | 1,106 | -191 |

### 11.2 Relative Error Count Changes

| Error type | Relative change |
|---|---:|
| Substitutions | 12.36% increase |
| Deletions | 51.43% reduction |
| Insertions | 325.76% increase |

### 11.3 Interpretation

The primary contribution to the lower WER was the reduction in deletion errors.

The reduction in deletions may indicate improved preservation of spoken content.

However, the clinical importance of the recovered words has not yet been assessed.

The increase in substitutions may introduce incorrect medical terminology or other clinically important information.

The increase in insertions is particularly relevant to the downstream SOAP generation task.

Inserted words may represent:

- Additional spoken content not represented in the reference.
- Repeated content.
- Filler words.
- Reference transcription differences.
- Timestamp-based evaluation differences.
- Unsupported or hallucinated content.

These possibilities must be distinguished through targeted audio and reference review.

Insertion errors must not automatically be classified as hallucinations.

### 11.4 Research Implication

Although the Qwen 1.7B configuration achieved a lower overall WER, the distribution of its errors differs substantially from the baseline.

A lower WER alone is insufficient to establish suitability for clinical documentation.

The clinical significance of substitutions, deletions and insertions must be investigated before final model selection.

---

## 12. Computational Performance

### 12.1 Qwen 1.7B V2 Runtime

| Metric | Value |
|---|---:|
| Original audio duration | 12,270.18 seconds |
| Total inference time | 1,189.3991 seconds |
| Total inference time | 19.8233 minutes |
| Total execution time | 1,211.414 seconds |
| Total execution time | 20.1902 minutes |
| Real-time factor | 0.096934 |
| Peak allocated GPU memory | 7.9092 GiB |

The real-time factor was calculated using total inference time divided by total original audio duration.

The configuration processed audio approximately 10.3 times faster than its original duration during inference.

The complete execution time also includes non-inference overhead.

### 12.2 Computational Feasibility Finding

The 1.7B model completed the development benchmark using a single NVIDIA Tesla T4 GPU with FP16 computation.

No additional external audio chunking was required for the successful V2 configuration.

The observed peak allocated GPU memory was within the available single-GPU capacity.

This demonstrates feasibility under the tested Kaggle environment.

It does not establish equivalent performance on the local CPU-only laptop.

Runtime comparisons with other ASR models must consider differences in model frameworks, precision, process lifecycle and audio processing strategies.

---

## 13. Qwen3-ASR 0.6B V2 Failure Investigation

### 13.1 Full-Length Experiment

The 0.6B V2 configuration was tested using the longest development recording:

    day1_consultation07 — doctor

The model completed inference but failed subsequent timestamp validation.

The reported error was:

    Nonmonotonic timestamps

### 13.2 Diagnostic Findings

| Metric | Value |
|---|---:|
| Native timestamp items | 994 |
| Backward timestamp events | 1 |
| Backward timestamp movement | 13.789 seconds |
| Zero-duration timestamp items | 132 |
| Timestamp items longer than 2 seconds | 28 |
| Maximum observed item duration | 24.56 seconds |
| Validated complete recordings | 0 |

The backward timestamp movement was substantial and could not be attributed to minor floating-point rounding.

The native timestamp sequence contained an item whose start time preceded the start time of the previous item.

The surrounding audio contained long pauses and unclear speech.

The affected region also intersected uncertainty-tagged reference intervals.

These observations provide context but do not establish the underlying cause of the alignment failure.

### 13.3 Decision

The invalid timestamp sequence was not repaired through:

- Timestamp sorting.
- Timestamp clamping.
- Arbitrary timestamp replacement.
- Removal of the affected words.

Such modifications could alter timestamp-based scoring and chronological transcript reconstruction.

Instead, a controlled external chunking feasibility experiment was conducted.

---

## 14. Qwen3-ASR 0.6B Chunking Feasibility

### 14.1 Chunking Configuration

The chunking strategy used:

| Parameter | Value |
|---|---:|
| Core chunk duration | 180 seconds |
| Left contextual overlap | 10 seconds |
| Right contextual overlap | 10 seconds |
| Maximum input chunk duration | 200 seconds |
| Precision | FP16 |
| Batch size | 1 |
| Word ownership | Global timestamp midpoint |

Contextual overlap was applied where available within the recording boundaries.

Only words belonging to the corresponding core interval were retained during reconstruction.

The chunk duration and overlap were practical engineering choices for feasibility testing.

They were not established as optimal through systematic hyperparameter evaluation.

### 14.2 Feasibility Recording

The feasibility experiment used the same longest doctor recording:

    day1_consultation07

| Metric | Value |
|---|---:|
| Original recording duration | 858.24 seconds |
| Processed duration including overlap | 938.24 seconds |
| Number of chunks | 5 |
| Successful native chunks | 5/5 |
| Total inference time | 77.299 seconds |
| Total execution time | 95.931 seconds |

### 14.3 Reconstruction Validation

| Metric | Value |
|---|---:|
| Native timestamp items across chunks | 1,068 |
| Retained timestamp items | 990 |
| Excluded overlap items | 78 |
| Invalid reconstructed timestamps | 0 |
| Backward reconstructed timestamps | 0 |
| Overlapping reconstructed timestamps | 0 |
| Retained zero-duration items | 128 |
| Retained items longer than 2 seconds | 14 |
| Maximum retained item duration | 22.16 seconds |

The initial chunked feasibility experiment successfully resolved the backward timestamp failure observed in the full-length recording.

However, zero-duration and unusually long timestamp items remained present.

### 14.4 Feasibility Accuracy

The reconstructed doctor recording was evaluated using the existing common scorer.

| Metric | Value |
|---|---:|
| Reference words | 253 |
| Substitutions | 13 |
| Deletions | 9 |
| Insertions | 31 |
| Total word errors | 53 |
| WER (%) | 20.9486 |
| Corresponding baseline WER (%) | 27.2727 |

Approximately 75.81% of annotated speaker time was excluded from scoring for this particular recording.

Consequently, this result represents a limited clear-interval assessment of one speaker recording.

It must not be interpreted as a complete consultation or development-set result.

### 14.5 Boundary Listening Review

All four internal chunk boundaries were reviewed through audio listening.

The review identified a possible omitted word near one boundary.

The corresponding native chunk outputs did not contain the suspected omitted word.

The reference in that region was unclear.

No manual transcript correction was introduced.

### 14.6 Feasibility Decision

The initial chunked feasibility experiment was considered technically successful.

The same chunking configuration was therefore retained for a complete development benchmark attempt.

---

## 15. Qwen3-ASR 0.6B Chunked Development V3

### 15.1 Objective

The V3 experiment attempted to apply the validated external chunking strategy uniformly across all 24 development recordings.

The model revision, forced aligner, precision and common evaluation methodology were retained.

### 15.2 Execution Progress

| Metric | Value |
|---|---:|
| Expected development recordings | 24 |
| Expected chunks | 80 |
| Native chunk outputs produced | 26 |
| Complete reconstructed recordings | 5 |
| Execution time before failure | 442.215 seconds |
| Execution time before failure | Approximately 7.37 minutes |

### 15.3 Timestamp Failure

The V3 experiment encountered another nonmonotonic timestamp failure.

Affected recording:

    day5_consultation06 — patient

Affected chunk:

    chunk01

Observed backward timestamp movement:

    15.396 seconds

The failure was detected during native timestamp validation.

The backward movement was substantial and was not a minor numerical rounding issue.

The experiment was stopped before producing a complete development result.

No GPU out-of-memory failure was observed during this V3 attempt.

### 15.4 Interpretation

The successful longest-recording feasibility test did not generalize to every development recording.

External chunking resolved the initial observed timestamp failure but did not eliminate timestamp reliability problems across the development dataset.

The underlying cause of the recurring alignment failures was not conclusively established.

---

## 16. Final Decision for Qwen3-ASR 0.6B

The tested Qwen3-ASR 0.6B configurations were excluded from the complete development benchmark comparison.

The decision was based on:

1. Full-length timestamp validation failure.
2. Repeated timestamp validation failure after external chunking.
3. Substantial backward timestamp movements.
4. Importance of timestamp reliability to the common evaluation protocol.
5. Importance of chronological reconstruction for downstream processing.
6. Additional engineering effort required to investigate unresolved alignment failures.
7. Available thesis time and computational resources.
8. Availability of a successfully completed Qwen3-ASR 1.7B configuration.

The partial V3 results were retained as feasibility and failure evidence.

No complete 12-case WER or CER result was reported for the 0.6B model.

No partial development results were included in the main comparative model ranking.

This exclusion is specific to the tested configurations and available project resources.

It does not establish that Qwen3-ASR 0.6B is generally unsuitable for speech recognition.

Alternative alignment strategies or model revisions may produce different results.

---

## 17. Research Findings and Decisions

| Finding | Research decision |
|---|---|
| Qwen 1.7B completed all 24 recordings | Retain for comparative evaluation |
| Qwen 1.7B reduced pooled WER and CER | Consider as a competitive candidate |
| Deletion errors decreased substantially | Investigate preservation of clinical information |
| Substitution errors increased | Investigate medical terminology and factual accuracy |
| Insertion errors increased substantially | Conduct targeted insertion and hallucination assessment |
| Qwen 0.6B full-length alignment failed | Investigate controlled chunking |
| Initial chunking feasibility succeeded | Attempt complete development benchmark |
| Full chunked benchmark encountered another alignment failure | Exclude tested 0.6B configurations |
| Common scorer remained unchanged | Preserve evaluation consistency |
| Reserved evaluation cases remained untouched | Retain for final evaluation |

The current decision is to retain Qwen3-ASR 1.7B V2 as an eligible open-model candidate.

A final open-model selection has not yet been made.

---

## 18. Reproducibility and Evidence Preservation

### 18.1 Executed Source Snapshots

The exact executed source implementations were preserved under:

    experiments/qwen3_asr_development/

Directory structure:

    experiments/qwen3_asr_development/
        .gitattributes
        v1/
            configs/
            src/
        v2/
            configs/
            src/
        v3/
            configs/
            src/

| Version | Python files | JSON files | Total |
|---|---:|---:|---:|
| V1 | 8 | 1 | 9 |
| V2 | 9 | 2 | 11 |
| V3 | 10 | 1 | 11 |
| Total | 27 | 4 | 31 |

The existing primary source and configuration directories were not overwritten.

Supporting dependencies were retained within each executed source snapshot to preserve the corresponding implementation context.

### 18.2 Successful Results Directory

    results/asr/qwen3_asr_1_7b_gpu_fp16_words_dev_v2/

This directory contains the successful 1.7B development experiment outputs, including:

- Native model outputs.
- Native outputs preserved before validation.
- Converted ASR transcripts.
- Word timestamp outputs.
- Doctor and patient transcription outputs.
- Speaker-level evaluation scores.
- Development comparison summary.
- Completion manifest.
- Runtime and reproducibility metadata.

### 18.3 Execution Evidence Directory

    results/asr/qwen3_development_execution_evidence/

The execution evidence includes:

- Original V1 implementation.
- Corrective V2 implementation.
- Chunked V3 implementation.
- Reconciliation diagnostics.
- Failed V1 experiment evidence.
- Failed 0.6B V2 experiment evidence.
- Chunking feasibility evidence.
- Failed 0.6B V3 experiment evidence.
- Execution logs.
- Validation reports.
- Final 0.6B exclusion decision.
- Archive manifest.

### 18.4 Executed Notebook

    notebooks/Kaggle_ASR_Qwen3_Development_V1_Executed.ipynb

The executed notebook was downloaded and retained locally.

The Kaggle GPU session was terminated after downloading the required results and execution evidence.

The executed notebook remains outside the current Git commit.

---

## 19. Archive Integrity Verification

### 19.1 Successful Development Results Archive

Archive:

    results/asr/archives/
    qwen3_asr_1_7b_gpu_fp16_words_dev_v2_COMPLETE.zip

SHA256:

    536968dcd2975f49a46cc55465b8e79fcc995d7e1d682b35594381f3f4a1a6c8

| Verification | Result |
|---|---|
| Archive integrity | PASS |
| Expected files | 124 |
| Extracted files | 124 |
| Byte-level extraction verification | PASS |

### 19.2 Consolidated Execution Evidence Archive

Archive:

    results/asr/archives/
    qwen3_development_execution_evidence_COMPLETE.zip

SHA256:

    9ff7546205b107e336e055ac84738b88e87e827580998e968a85315aeca11f9d

| Verification | Result |
|---|---|
| Archive integrity | PASS |
| Expected files | 137 |
| Extracted files | 137 |
| Byte-level extraction verification | PASS |

### 19.3 Combined Verification

All 261 extracted files were verified against the corresponding original archive contents using SHA256.

No extraction-related content mismatches were detected.

The downloaded archives were retained separately from their extracted contents.

---

## 20. Source Validation and Git Preservation

### 20.1 Source Synchronization

All 31 executed source and configuration files were copied from the verified execution evidence.

Each copied file was verified against its corresponding archived source file using SHA256.

### 20.2 Syntax and Configuration Validation

| Verification | Result |
|---|---|
| Python syntax compilation | 27/27 PASS |
| JSON parsing | 4/4 PASS |
| Source copy integrity | 31/31 PASS |
| Common scorer consistency | 4/4 PASS |

Python compilation establishes syntax validity.

It does not independently establish successful runtime execution.

### 20.3 Source Content Review

A heuristic source scan was conducted before Git staging.

| Finding category | Count |
|---|---:|
| Possible hardcoded credentials | 0 |
| Possible API tokens | 0 |
| Private keys | 0 |
| Machine-specific paths | 0 |
| Possible embedded clinical text | 0 |
| Consultation identifier references | 18 |

The 18 consultation identifier findings were manually inspected.

They corresponded to:

- Development case definitions.
- Pilot case definitions.
- Smoke experiment identifiers.
- Regression test identifiers.

No source changes were required for these findings.

The scan was precautionary and does not constitute a comprehensive security or privacy audit.

### 20.4 Git Line-Ending Preservation

The local Git configuration uses:

    core.autocrlf=true

A scoped .gitattributes file was introduced under:

    experiments/qwen3_asr_development/.gitattributes

Content:

    # Preserve exact executed experimental source bytes.
    *.py -text
    *.json -text

This prevents automatic Git line-ending conversion for the archived Python and JSON source snapshots.

The existing repository-wide Git configuration was not changed.

### 20.5 Staged Source Verification

All 31 staged source and configuration files were compared against their local copies using SHA256.

Result:

    Expected files: 31
    Verified staged files: 31
    Exact Git source preservation: PASS

The Git staging area therefore preserved the exact bytes of the executed source snapshots.

### 20.6 Accepted Whitespace Warnings

A Git whitespace check recognizing CRLF line endings identified three remaining trailing whitespace occurrences:

    v1/src/run_asr_large_v3_development.py:209
    v2/src/run_asr_large_v3_development.py:209
    v3/src/run_asr_large_v3_development.py:209

These occurrences correspond to the same supporting source line preserved across the three experimental versions.

The whitespace check returned exit code 2.

The occurrences were accepted intentionally to preserve the exact executed source bytes.

No whitespace cleanup or source normalization was applied.

The warnings are source formatting issues and are not evidence of a Python syntax or execution failure.

### 20.7 Git Scope

The current source preservation commit is intended to include:

- 31 executed Python and JSON source files.
- One scoped .gitattributes file.
- This internal findings document.

Experimental results, raw audio, native transcription outputs and executed notebooks are not included in this commit.

The results directory remains Git-ignored.

---

## 21. Limitations

The following limitations remain relevant to the interpretation of the results:

1. The successful Qwen 1.7B result is based on 12 development consultations.

2. The reserved evaluation dataset has not yet been used.

3. The primary evaluation excludes uncertainty-tagged reference intervals.

4. Approximately 40.46% of annotated speaker time is excluded from the primary development evaluation.

5. Timestamp differences between models may affect hypothesis word inclusion near excluded intervals.

6. Zero-duration and unusually long timestamp items were observed during Qwen experiments.

7. The clinical significance of substitutions, deletions and insertions has not yet been systematically assessed.

8. The increase in insertion errors requires further investigation.

9. The underlying cause of the recurring 0.6B alignment failures was not conclusively established.

10. The external chunking configuration was selected for practical feasibility rather than demonstrated optimality.

11. Runtime comparisons are affected by differences in execution frameworks and model configurations.

12. Independent local rescoring of the completed Qwen development results remains pending.

13. Downstream chronological transcript reconstruction and SOAP generation compatibility require additional validation.

14. The successful development result does not establish clinical deployment readiness.

15. No final ASR model selection has been made.

---

## 22. Pending Activities

The following activities remain:

- Independent local verification of Qwen development scoring.
- Consolidation of completed open-model development results.
- Per-consultation and per-speaker accuracy comparison.
- Timestamp quality comparison.
- Clinical terminology assessment.
- Negation preservation assessment.
- Medication and dosage transcription assessment.
- Targeted insertion and unsupported-content assessment.
- Commercial API eligibility verification.
- Commercial API development benchmarking.
- Final open-model and API model selection.
- Configuration freeze before reserved evaluation.
- Downstream SOAP generation compatibility assessment.

---

## 23. Conclusion

Qwen3-ASR 1.7B V2 successfully completed the development benchmark on all 12 PriMock57 development consultations.

The configuration achieved:

- WER of 11.179622%.
- CER of 7.321089%.
- Relative WER reduction of 14.73% compared with Whisper small.en.
- Relative CER reduction of 16.81% compared with Whisper small.en.
- Reduction of 191 total word errors.
- Reduction of 450 deletion errors.

The model demonstrated computational feasibility on a single NVIDIA Tesla T4 GPU.

However, its increased substitution and insertion counts require targeted clinical error assessment before final model selection.

The tested Qwen3-ASR 0.6B configurations encountered repeated timestamp validation failures, including after controlled external chunking.

The 0.6B configurations were therefore excluded from the complete development comparison on technical feasibility grounds.

The successful and failed experiments were retained with their executed source implementations, native outputs, validation evidence and reproducibility metadata.

The common evaluation methodology was preserved.

Qwen3-ASR 1.7B V2 remains an eligible open-model candidate for the consolidated development benchmark comparison.

The final ASR selection will be based on comparative transcription accuracy, clinical error characteristics, timestamp reliability, computational feasibility and downstream compatibility.

The 45 reserved evaluation consultations remain untouched.

---

End of document.
