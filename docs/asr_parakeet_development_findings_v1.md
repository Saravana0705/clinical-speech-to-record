
# Parakeet TDT 0.6B V2 – Development Benchmark Findings

## 1. Purpose

The purpose of this experiment was to evaluate NVIDIA Parakeet TDT
0.6B V2 as an open-source ASR candidate for clinical consultation
transcription.

The experiment extends the earlier single-case smoke testing to all
12 development consultations from the PriMock57 dataset.

The objectives were to:

- Evaluate transcription accuracy across multiple consultations.
- Compare performance against the existing Whisper small.en baseline.
- Compare performance against Whisper large-v3.
- Evaluate computational feasibility under the available GPU constraints.
- Investigate the distribution of transcription errors.
- Determine whether Parakeet should remain a candidate for final
  ASR model selection.

This experiment is part of development-stage model benchmarking.
The 45 reserved evaluation consultations were not used.

## 2. Experiment Identification

| Parameter | Value |
|---|---|
| Experiment ID | parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3 |
| Model | NVIDIA Parakeet TDT 0.6B V2 |
| Model repository | nvidia/parakeet-tdt-0.6b-v2 |
| Model revision | c00e38779b028d48624b08ab3d9909952db43901 |
| Model parameters | Approximately 600 million |
| Language | English |
| Framework | NVIDIA NeMo |
| NeMo version | 3.0.0 |
| PyTorch version | 2.11.0+cu130 |
| Precision | FP32 |
| Execution platform | Kaggle |
| GPU | NVIDIA Tesla T4 |
| GPUs used for inference | 1 |
| Batch size | 1 |
| Development consultations | 12 |
| Speaker recordings | 24 |
| External audio chunks | 80 |
| Execution mode | Isolated subprocess per chunk |
| Execution date | 15–16 December 2026 |
| Implementation commit | 117eeeac37cfdaac09eb107ef04719d983346d51 |

Model weights SHA256:

    d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c

## 3. Motivation for Model Selection

Parakeet was selected as a non-Whisper open-source ASR candidate
during the ASR system landscape investigation.

The reasons for investigating this model included:

- Relatively small model size.
- Support for English speech recognition.
- Native word-level and segment-level timestamps.
- Potential for efficient GPU inference.
- An architecture different from the Whisper model family.
- Competitive transcription performance reported in general ASR
  benchmarks.

The model was not selected as the final ASR system based on
published benchmark results.

Its suitability for clinical consultation transcription needed to
be evaluated using the project's own dataset and evaluation protocol.

## 4. Previous Feasibility Findings

### 4.1 Full-Length FP32 Inference

The original single-case smoke experiment successfully processed
both doctor and patient recordings using full-length FP32 inference.

However, full-length inference failed during development benchmarking
when processing a longer recording of approximately 858 seconds.

The failure was caused by insufficient GPU memory.

### 4.2 Mixed-Precision Feasibility

An additional mixed-precision FP16 feasibility experiment was
performed to investigate whether GPU memory consumption could
be reduced.

This experiment also encountered an out-of-memory error.

Therefore, full-length inference was not considered sufficiently
reliable for the available Kaggle Tesla T4 environment.

### 4.3 Chunked FP32 Inference

External audio chunking was introduced to reduce GPU memory
requirements.

The chunked smoke experiment demonstrated that shorter audio
segments could be processed successfully.

However, a CUDA illegal memory access error occurred when
multiple chunks were processed using the same model process.

The remaining chunks were successfully processed using isolated
subprocesses.

Based on these observations, the development benchmark used
FP32 inference with external audio chunking and isolated
subprocess execution.

Detailed feasibility findings are available in:

- docs/asr_parakeet_smoke_findings_v1.md
- docs/asr_parakeet_feasibility_findings_v1.md

## 5. Final Development Benchmark Configuration

### 5.1 Audio Chunking

The following chunking configuration was used:

| Parameter | Value |
|---|---|
| Core chunk duration | 180 seconds |
| Left context | Up to 10 seconds |
| Right context | Up to 10 seconds |
| Maximum chunk input duration | 200 seconds |
| Audio sample rate | 16 kHz |
| Audio channels | Mono |
| Speaker handling | Separate doctor and patient recordings |
| Word timestamps | Enabled |
| Segment timestamps | Enabled |
| External vocabulary hints | None |
| Post-transcription correction | None |

Each recording was divided into consecutive core intervals.

Additional audio context was included before and after each core
interval where available.

The additional context was intended to reduce transcription
problems near chunk boundaries.

### 5.2 Timestamp Reconstruction

Native word timestamps were converted from chunk-relative
timestamps to recording-relative timestamps.

Word ownership was determined using the midpoint of each word.

A word was retained when its midpoint belonged to the
corresponding core interval.

Half-open core intervals were used to avoid retaining the same
boundary word from multiple chunks. The final recording endpoint
was handled separately.

This approach was intended to reduce duplicate words introduced
by overlapping audio context.

It does not guarantee that all boundary-related transcription
errors are eliminated.

### 5.3 Isolated Subprocess Execution

Each audio chunk was processed in a separate subprocess.

The model was loaded independently for each chunk.

This implementation was selected to reduce the risk of CUDA
memory errors observed during repeated inference in a shared
model process.

The approach prioritised execution reliability over maximum
computational efficiency.

### 5.4 Checkpoint Handling

Each successfully processed chunk was saved as a native
inference checkpoint.

The benchmark runner validated checkpoint compatibility before
reusing existing results.

Validation included:

- Chunk identity and metadata.
- Audio chunk SHA256.
- Model identity and revision.
- Execution environment.
- Model weights SHA256.
- Native timestamp validity.

The checkpoint mechanism allowed completed inference results
to be reused without repeating model inference.

## 6. Development Dataset

The experiment used the existing 12-case development split.

| Consultation |
|---|
| day1_consultation07 |
| day1_consultation08 |
| day1_consultation09 |
| day2_consultation07 |
| day2_consultation08 |
| day3_consultation04 |
| day3_consultation06 |
| day4_consultation02 |
| day4_consultation04 |
| day5_consultation02 |
| day5_consultation06 |
| day5_consultation08 |

Dataset commit:

    cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5

### 6.1 Audio Statistics

| Metric | Value |
|---|---:|
| Consultations | 12 |
| Doctor recordings | 12 |
| Patient recordings | 12 |
| Total recordings | 24 |
| Doctor chunks | 40 |
| Patient chunks | 40 |
| Total chunks | 80 |
| Original audio duration | 12,270.18 seconds |
| Processed audio duration | 13,390.18 seconds |
| Additional overlap duration | 1,120 seconds |
| Additional audio processing | 9.13% |

The audio duration represents the combined duration of the
separate doctor and patient recordings.

It does not represent the elapsed duration of the consultations.

The 45 reserved evaluation consultations were excluded from
this experiment.

## 7. Evaluation Methodology

The existing development evaluation implementation was reused.

Evaluation script:

    src/evaluate_asr_development.py

The primary evaluation metrics were:

- Word Error Rate (WER).
- Character Error Rate (CER).
- Word substitutions.
- Word deletions.
- Word insertions.

The existing clear-interval evaluation protocol and text
normalisation rules were retained.

Reference intervals containing uncertainty annotations were
excluded according to the existing evaluation implementation.

The same reference scoring scope was used for the compared
ASR configurations.

The primary evaluation included 9,893 reference words across
the 12 development consultations.

Before Parakeet inference, the benchmark runner successfully
reproduced the existing baseline WER and CER.

This confirmed compatibility with the existing scoring
implementation.

No LLM-based transcript correction was applied before scoring.

## 8. Execution Results

### 8.1 Completion Status

| Verification | Result |
|---|---|
| Development consultations completed | 12/12 |
| Speaker recordings completed | 24/24 |
| Audio chunks processed | 80/80 |
| Valid inference checkpoints | 80/80 |
| Missing checkpoints | 0 |
| Invalid checkpoints | 0 |
| Transcript reconstruction | PASS |
| Baseline WER reproduction | PASS |
| Baseline CER reproduction | PASS |
| Benchmark finalisation | PASS |
| Results archive integrity | PASS |
| Local extraction integrity | PASS |

The complete development benchmark was executed successfully.

### 8.2 Execution Duration

| Metric | Value |
|---|---:|
| Start time (UTC) | 2026-12-15 23:45:04 |
| End time (UTC) | 2026-12-16 00:51:20 |
| Total execution duration | 3,976.36 seconds |
| Total execution duration | 66.27 minutes |
| Average wall-clock time per chunk | 49.70 seconds |
| Original audio duration | 204.50 minutes |
| Processed audio duration | 223.17 minutes |
| Execution RTF relative to original audio | 0.3241 |
| Execution RTF relative to processed audio | 0.2970 |

The execution real-time factor (RTF) was calculated by dividing
the measured execution duration by the corresponding audio
duration.

The measured execution duration includes subprocess
initialisation, repeated model loading, inference and checkpoint
handling.

It should not be interpreted as model inference time alone.

The runtime also does not represent an optimised production
deployment of Parakeet.

## 9. Pooled Transcription Accuracy

### 9.1 Comparison Against Whisper small.en

| Metric | Whisper small.en | Parakeet V2 Chunked |
|---|---:|---:|
| Reference words | 9,893 | 9,893 |
| Substitutions | 356 | 293 |
| Deletions | 875 | 829 |
| Insertions | 66 | 160 |
| Total word errors | 1,297 | 1,282 |
| WER (%) | 13.1103 | 12.9587 |
| CER (%) | 8.8002 | 8.7951 |

### 9.2 Improvement Against Baseline

| Metric | Change |
|---|---:|
| Substitutions | -63 |
| Deletions | -46 |
| Insertions | +94 |
| Total word errors | -15 |
| Absolute WER reduction | 0.1516 percentage points |
| Relative WER reduction | 1.16% |
| Absolute CER reduction | 0.0051 percentage points |

Parakeet achieved a marginal reduction in overall WER compared
with the Whisper small.en baseline.

The reduction was primarily associated with fewer substitution
and deletion errors.

However, the number of insertion errors increased considerably.

The reduction in CER was very small.

Therefore, the overall improvement against the baseline should
be considered marginal rather than substantial.

No statistical significance test has been performed at this stage.

## 10. Comparison With Whisper large-v3

Whisper large-v3 and Parakeet were evaluated using the same
development consultations and primary reference scoring scope.

The current development-stage comparison indicates that
Whisper large-v3 achieves a lower pooled WER than Parakeet.

Parakeet achieves fewer substitution errors than the Whisper
configurations.

However, these observations alone are insufficient to determine
which model is more suitable for clinical transcription.

The clinical importance of individual transcription errors
must also be considered.

Detailed comparative findings across all shortlisted models
will be consolidated after completing the remaining ASR
development experiments.

Reference:

    docs/asr_large_v3_development_findings_v1.md

## 11. Error Distribution Analysis

### 11.1 Substitution Errors

Parakeet produced 293 substitution errors compared with
356 substitution errors from the baseline.

This represents a reduction of 63 errors, or approximately 17.7%.

The reduction is potentially relevant to clinical transcription
because substitutions may affect medical terminology, symptoms,
medications and other clinical information.

However, the clinical importance of the reduced substitutions
has not yet been assessed.

A lower substitution count does not automatically imply better
medical terminology recognition.

### 11.2 Deletion Errors

Parakeet produced 829 deletion errors compared with
875 deletion errors from the baseline.

This represents a reduction of 46 errors, or approximately 5.3%.

Deletion errors remain the largest component of the total
word errors for both configurations.

Further analysis is required to distinguish clinically important
omissions from omissions of fillers, repetitions and other
conversational expressions.

### 11.3 Insertion Errors

Parakeet produced 160 insertion errors compared with
66 insertion errors from the baseline.

This represents an increase of 94 errors, or approximately 142.4%.

The increase requires further investigation.

Potential contributing factors include:

- Differences in model transcription behaviour.
- Repeated or additional conversational words.
- Transcription of fillers.
- Differences in timestamp alignment.
- External chunking and boundary reconstruction.
- Recognition errors during silence or unclear speech.

These are possible explanations rather than confirmed causes.

Insertion errors should not automatically be classified as
hallucinations.

Audio and reference transcript review are required to determine
whether inserted content was actually spoken.

### 11.4 Overall Error Composition

| Error type | Baseline share (%) | Parakeet share (%) |
|---|---:|---:|
| Substitutions | 27.45 | 22.85 |
| Deletions | 67.46 | 64.66 |
| Insertions | 5.09 | 12.48 |

The error composition differs between the two configurations.

Although Parakeet produces slightly fewer total word errors,
it produces a higher proportion of insertion errors.

This difference may be relevant to downstream SOAP note
generation and should be investigated during clinical
error analysis.

## 12. Comparison With Earlier Smoke Experiments

The original Parakeet smoke experiment used full-length FP32
inference on day1_consultation08.

The later feasibility experiment used external audio chunking
on the same consultation.

| Configuration | WER (%) | CER (%) |
|---|---:|---:|
| Whisper small.en baseline | 16.78 | 9.91 |
| Parakeet full-length FP32 smoke | 13.56 | 8.01 |
| Parakeet chunked FP32 smoke | 15.57 | 9.38 |
| Parakeet V3 development benchmark, same case | 15.57 | Pending detailed verification |

The earlier chunked smoke experiment produced 15 additional
word errors compared with the full-length Parakeet smoke
experiment.

This indicates that changing the audio processing configuration
can affect transcription accuracy.

However, the full-length configuration could not reliably
process the longer development recordings within the available
GPU memory.

The chunked configuration was therefore selected based on
technical feasibility.

The difference between full-length and chunked inference should
be considered when interpreting Parakeet benchmark results.

The full development benchmark evaluates the feasible chunked
configuration, rather than unrestricted full-length Parakeet
inference.

## 13. Checkpoint Reuse Verification

After successful completion of all 80 chunks, the benchmark
runner was executed again to verify checkpoint reuse.

| Verification | Result |
|---|---|
| Expected checkpoints | 80 |
| Reused checkpoints | 80 |
| Checkpoint contents unchanged | True |
| Checkpoint modification times unchanged | True |
| Reuse execution duration | 4.72 seconds |
| Verification status | PASS |

All completed checkpoints were successfully reused.

No additional inference was required during this verification.

This demonstrates that the implementation can recognise and
reuse previously completed inference results.

An actual interrupted full development run was not performed
during this experiment.

Therefore, checkpoint reuse was verified, but recovery from
an unexpected interruption of the full benchmark was not
independently demonstrated.

## 14. Research Findings

The main findings from the Parakeet development benchmark are:

### Finding 1: Technical feasibility was demonstrated

The full-length configuration encountered GPU memory limitations.

External audio chunking and isolated subprocess execution
enabled successful processing of all 12 development consultations.

### Finding 2: Overall accuracy improvement was marginal

Parakeet achieved a pooled WER of 12.9587%, compared with
13.1103% for the existing baseline.

The absolute improvement was approximately 0.15 percentage
points.

This improvement is smaller than the improvement observed
during the original single-case smoke experiment.

This demonstrates the importance of evaluating models across
multiple consultations rather than selecting a model based
on a single example.

### Finding 3: Error composition changed

Parakeet produced fewer substitutions and deletions but
considerably more insertions than the baseline.

The clinical implications of this difference require further
investigation.

### Finding 4: Computational feasibility required trade-offs

The chunked configuration enabled execution within the
available GPU environment.

However, isolated subprocess execution introduced repeated
model loading and process initialisation overhead.

The configuration was selected for reliability rather than
maximum inference efficiency.

### Finding 5: WER alone is insufficient for clinical selection

The current WER and CER results do not establish which
configuration preserves clinically important information
most accurately.

Clinical terminology, medication names, negations, symptoms
and other important information must be evaluated separately.

### Finding 6: Model rankings may depend on the evaluation metric

Parakeet achieves a marginally lower CER than the baseline
and fewer substitution errors.

Whisper large-v3 currently achieves a lower pooled WER
than Parakeet.

These observations indicate that different evaluation metrics
may favour different ASR configurations.

A final decision should consider the intended downstream
clinical documentation use case.

## 15. Limitations

The following limitations apply to this experiment:

1. The experiment used 12 development consultations rather
   than the reserved evaluation dataset.

2. PriMock57 contains simulated clinical consultations.
   Performance may differ for real clinical recordings.

3. The primary scoring protocol excludes uncertainty-annotated
   reference intervals.

4. Doctor and patient recordings were available separately.
   Automatic speaker diarization was not evaluated.

5. Parakeet required external audio chunking, while the
   compared Whisper configurations used different audio
   processing mechanisms.

6. Chunk boundaries may influence transcription accuracy
   and timestamp reconstruction.

7. The selected chunk duration and overlap were engineering
   decisions based on available computational resources.
   They were not established as globally optimal settings.

8. The models differ in architecture, precision, inference
   framework and execution configuration.

9. Runtime measurements reflect the implemented configurations
   rather than a controlled comparison of model architecture
   alone.

10. Clinical phrase accuracy has not yet been systematically
    evaluated.

11. Statistical significance of the observed accuracy
    differences has not been established.

12. Downstream SOAP note generation using Parakeet transcripts
    has not yet been evaluated.

13. Detailed case-level CER, speaker-level comparisons and
    runtime decomposition require consolidated verification.

14. Independent clinical validation is not part of this
    experiment.

## 16. Provisional Model Decision

Decision: Retain Parakeet as a candidate for final ASR
model selection.

The reasons for retaining the model are:

- Successful completion of all development consultations.
- Marginal improvement in WER compared with the baseline.
- Lower substitution and deletion counts than the baseline.
- Native word-level and segment-level timestamp support.
- Demonstrated feasibility using the available GPU environment.
- Representation of a non-Whisper ASR architecture.

The reasons for not selecting Parakeet as the final model
at this stage are:

- Only marginal improvement over the baseline.
- Higher insertion count.
- Lower pooled WER currently achieved by Whisper large-v3.
- Computational overhead from isolated subprocess execution.
- Clinical phrase accuracy not yet assessed.
- Remaining shortlisted ASR candidates not yet fully evaluated.

No further Parakeet GPU experiments are currently planned.

Additional experiments should only be considered if the
subsequent comparative analysis identifies a specific
research question that requires them.

## 17. Reproducibility and Experiment Artifacts

### 17.1 Implementation Files

- src/run_asr_parakeet_development_v3.py
- src/run_parakeet_chunk_worker_v3.py
- src/run_asr_parakeet_development.py
- src/run_asr_large_v3_development.py
- src/evaluate_asr_development.py
- tests/test_parakeet_chunking_v3.py

### 17.2 Executed Notebook

    notebooks/Kaggle_ASR_Parakeet_Development_V3_Executed.ipynb

### 17.3 Benchmark Results Directory

    results/asr/
        parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3/

Important files include:

- chunk_manifest.json
- comparison_summary.json
- completion_manifest.json
- speaker_scores.json
- runtime.json
- worker_environment.json
- native inference outputs
- native request metadata
- subprocess execution logs
- reconstructed consultation transcripts

### 17.4 Execution Evidence Directory

    results/asr/parakeet_v3_development_execution_evidence/

Important evidence files include:

- source_verification.json
- gpu_environment_initial.json
- nvidia_smi_initial.txt
- initial_packages.json
- pip_freeze.txt
- pip_check.txt
- post_install_validation.txt
- torch_constraints.txt
- chunk_preparation_validation.json
- inference_execution.json
- checkpoint_validation.json
- checkpoint_reuse_validation.json
- archive_validation.json
- Executed source code copies.

### 17.5 Results Archive

    results/asr/archives/
        parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3_COMPLETE.zip

| Parameter | Value |
|---|---|
| Archive size | 1,804,461 bytes |
| Files | 318 |
| Completed consultations | 12 |
| ZIP integrity | PASS |
| Transcript hash verification | PASS |
| Local extraction verification | 318/318 PASS |

Archive SHA256:

    065295534ffdf361394b260dc195ad7872747c25913715f539b0334f3cba9aa7

### 17.6 Execution Evidence Archive

    results/asr/archives/
        parakeet_v3_development_execution_evidence.zip

| Parameter | Value |
|---|---|
| Archive size | 26,636 bytes |
| Files | 17 |
| ZIP integrity | PASS |
| Local extraction verification | 17/17 PASS |

### 17.7 Local Integrity Verification

Following download and extraction, every extracted file was
compared against the corresponding ZIP archive entry using
SHA256.

All 335 files passed verification.

An initial extraction encountered existing-file conflicts
because the destination directory contained earlier local
validation outputs.

The existing directory was preserved under a separate backup
name, and the benchmark archive was extracted into a clean
destination.

The subsequent SHA256 verification confirmed successful
extraction.

No GPU inference was repeated.

### 17.8 Data and Repository Handling

The Kaggle notebook and input datasets were maintained
privately.

The benchmark results and execution evidence were stored
under the Git-ignored results directory.

The environment credential file remained Git-ignored.

The executed notebook was retained locally.

The reserved evaluation consultations were not included
in the development benchmark.

## 18. Next Steps

The next planned activities are:

1. Complete Qwen3-ASR 1.7B development benchmarking.

2. Complete Qwen3-ASR 0.6B development benchmarking.

3. Consolidate case-level, speaker-level and computational
   performance across all open-source ASR candidates.

4. Complete API provider eligibility checks.

5. Execute development benchmarking for eligible API-based
   ASR candidates.

6. Perform comparative clinical error analysis.

7. Investigate clinically important substitutions, deletions,
   insertions and unsupported transcription content.

8. Select the final open-source and API-based ASR
   configurations using the combined research findings.

9. Freeze the selected configurations and evaluation protocol
   before accessing the reserved evaluation dataset.

## 19. Experiment Status

| Activity | Status |
|---|---|
| Parakeet smoke testing | Completed |
| Full-length feasibility testing | Completed |
| Chunked inference feasibility testing | Completed |
| Development benchmark implementation | Completed |
| Full development benchmark execution | Completed |
| Checkpoint reuse verification | Completed |
| Results download and preservation | Completed |
| Local archive integrity verification | Completed |
| Initial pooled performance analysis | Completed |
| Findings documentation | Completed |
| Consolidated comparative analysis | Pending |
| Clinical error analysis | Pending |
| Final ASR model selection | Pending |

Overall status:

The Parakeet TDT 0.6B V2 chunked development benchmark
has been successfully completed.

The model remains a candidate for final ASR selection.

Further selection decisions will be made after completing
the remaining ASR benchmarks and comparative clinical
error analysis.
