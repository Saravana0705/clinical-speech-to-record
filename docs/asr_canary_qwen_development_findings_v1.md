# Canary-Qwen 2.5B - Development Benchmark Findings

**Date:** 22 December 2026

**Experiment ID:** `canary_qwen_2_5b_gpu_fp32_chunked_dev_v1`

**Status:** Full development inference and supplementary evaluation completed.

## 1. Candidate selection

Canary-Qwen 2.5B was investigated as part of the expanded recent
open-model ASR discovery and benchmarking work.

Model: `nvidia/canary-qwen-2.5b`

Model revision:
`b1469e1bba1cfe140205529c79c434ca47180960`

Licence recorded in model metadata: CC BY 4.0.

Hugging Face repository creation: 26 June 2025.

Model repository last modified, as recorded during investigation:
21 April 2026.

Official model source:
https://huggingface.co/nvidia/canary-qwen-2.5b

The investigation focused on English speech recognition rather
than general audio question answering or conversational responses.

## 2. Experimental configuration

| Parameter | Configuration |
|---|---|
| Environment | Kaggle |
| GPU | NVIDIA Tesla T4 |
| GPUs used for inference | 1 |
| Model precision | FP32 |
| NeMo version | 3.1.0 |
| Transformers version | 5.18.0 |
| Audio sampling rate | 16000 Hz |
| Chunk duration | 30 seconds |
| Chunk overlap | 0 seconds |
| Maximum new tokens | 256 |
| Sampling | Disabled |
| Thinking mode | Disabled |
| Seed | 42 |
| Speaker roles | Known from separate audio recordings |
| Native word timestamps | Not available in tested implementation |

The model was loaded successfully after dependency investigation.

FP32 inference was performed on cuda:0. The execution evidence
preserves the dependency installation, model loading, decoding
configuration and feasibility investigations.

## 3. Feasibility investigation

The short-audio test demonstrated that the model could generate
a transcription rather than a response to the conversation.

The complete-consultation feasibility investigation used
day3_consultation06, with both doctor and patient recordings.

- Recordings: 2
- Audio duration: 457.2 seconds
- Inference duration: 44.6299 seconds
- Real-time factor: 0.0976
- Completed chunks: 16
- Generated words before evaluation normalization: 587

Manual listening indicated reasonable consistency with the
conversation and medical terminology in the reviewed recordings.
No obvious unsupported repetition or significant missing words
were observed during that limited feasibility review.

The 30-second and 60-second chunk boundaries were reviewed for
both recordings. No obvious duplication or omission was observed
at those reviewed boundaries.

This is qualitative feasibility evidence, not exhaustive
transcription or timestamp accuracy validation.

## 4. Full development execution

| Parameter | Result |
|---|---:|
| Development consultations | 12 |
| Recordings | 24 |
| Total audio duration (seconds) | 12270.18 |
| Total inference time (seconds) | 1197.4673 |
| Real-time factor | 0.097592 |
| Completed chunks | 420 |
| Reused chunks | 16 |
| Empty transcription chunks | 6 |
| Generated words before normalization | 16028 |
| Peak GPU allocated memory (GiB) | 9.745 |
| Recordings with execution PASS status | 23 |
| Recordings with REVIEW status | 1 |
| Generation-limit flags | 1 |
| Excluded recordings | 0 |
| Manual transcript corrections | 0 |

All development recording and chunk evidence was preserved.

The reported RTF uses the sum of separate doctor and patient
recording durations. It represents the recorded inference time,
not complete end-to-end application latency.

## 5. Unsupported repetitive generation

An anomaly was identified in:

- Consultation: day5_consultation06
- Recording: patient
- Chunk number: 20
- Zero-based chunk index: 19
- Audio interval: 570–600 seconds

The model generated 255 words and reached the configured
256-token limit.

Only eight unique words were present. The phrase "and end"
occurred 123 times.

Manual listening identified low-volume unintelligible audio
followed by silence. The repeated words were not supported
by the reviewed audio.

The initial generated sentence could not be reliably verified
because of the poor intelligibility.

The raw transcription was retained without manual correction,
token-limit adjustment or recording exclusion.

The remaining chunks and recordings were completed using
the original frozen inference configuration.

This anomaly demonstrates a limitation of the tested
configuration under the observed audio conditions. It does
not establish a general failure rate for the model.

## 6. Evidence validation

Archive:

`results/asr/archives/canary_qwen_development_execution_v1_COMPLETE.zip`

Archive SHA256:

`d92abb14263d0309b8c2916cd944795bbd76630de63b7a77635c3b6954108cf0`

Extracted evidence:

`results/asr/canary_qwen_development_execution_v1/`

Executed notebook:

`notebooks/Kaggle_ASR_Canary_Qwen_Development_V1_Executed.ipynb`

Notebook SHA256:

`b1b883ac719977d4091d5db15bed6ce5566d1baf7343b06c9d19e446578d4d76`

Validation results:

- Archive integrity: PASS
- Notebook integrity: PASS
- Evidence manifest: PASS
- Verified payload files: 471/471
- Recording files: 24/24
- Chunk files: 420/420
- Complete audio coverage: PASS
- Documented generation anomaly retained: PASS
- Reserved evaluation cases used: False

Structural validation passed with one documented generation
quality anomaly. Structural success does not establish
transcription correctness.

## 7. Quantitative evaluation methodology

The existing full-transcript sensitivity evaluation protocol
was reused.

Policy: `full_transcript_sensitivity_v1`

The frozen reference set, annotation marker removal,
normalization, spelling canonicalization and whitespace-free
CER calculation were preserved.

All original generated lexical content was included,
including the unsupported repetitions.

Doctor and patient recordings were aligned separately.
Overall WER and CER were calculated from pooled edit counts.

Historical Whisper small.en full-transcript edit-count
regression: PASS.

The primary clear-interval evaluation was not performed
because native word-level timestamps were unavailable in
the tested configuration.

Evaluation script:

`src/evaluate_asr_canary_qwen_development_v1.py`

Evaluation reports:

`results/evaluation/asr_canary_qwen_development_v1/`

## 8. Quantitative results

| Metric | Result |
|---|---:|
| Reference words | 16446 |
| Word substitutions | 747 |
| Word deletions | 979 |
| Word insertions | 580 |
| Total word errors | 2306 |
| Reference characters | 64522 |
| Character substitutions | 1101 |
| Character deletions | 3071 |
| Character insertions | 2156 |
| Total character errors | 6328 |
| Full-transcript WER (%) | 14.0216 |
| Full-transcript CER (%) | 9.8075 |
| Primary clear-interval WER | N/A |
| Primary clear-interval CER | N/A |

### Speaker-level results

| Speaker | Reference words | Word errors | WER (%) | CER (%) |
|---|---:|---:|---:|---:|
| Doctor | 9874 | 1027 | 10.4011 | 7.0923 |
| Patient | 6572 | 1279 | 19.4614 | 14.2408 |

Patient speech exhibited approximately 9.06 percentage
points higher WER than doctor speech.

These known speaker-role results do not measure automatic
diarization or speaker attribution accuracy.

### Historical baseline comparison

| Model | Full WER (%) | Full CER (%) |
|---|---:|---:|
| Whisper small.en | 16.2228 | 11.2938 |
| Canary-Qwen 2.5B | 14.0216 | 9.8075 |

WER improvement: 2.2011 percentage points.

Relative WER reduction: 13.5682%.

Canary-Qwen provisionally ranks fifth among the ten
configurations with full-transcript development results,
for both WER and CER.

Final comparison and paired statistical analysis remain
pending in Z.15.

## 9. Anomaly consultation results

For day5_consultation06:

- Doctor WER: 6.50%
- Patient WER: 50.43%
- Pooled consultation WER: 26.42998%
- Pooled consultation CER: 18.97343%
- Word insertions: 264
- Total word errors: 402

Approximately 45.52% of the experiment's word insertions
occurred in this consultation.

The confirmed repetition anomaly is a relevant contributor.
The exact number of errors attributable to the anomalous
chunk has not been separately established.

## 10. Findings and decision

Canary-Qwen demonstrated successful chunked clinical speech
transcription and improved full-transcript WER and CER over
the historical Whisper small.en baseline.

The tested configuration achieved an RTF of approximately
0.0976 on one Kaggle T4 GPU.

Several other benchmarked configurations achieved better
full-transcript lexical accuracy.

The lack of native word-level timestamps prevents direct
use with the current primary interval-scoring protocol
and timestamp-dependent transcript merging.

A confirmed unsupported repetition anomaly was identified
under low-volume and silent audio conditions.

Decision:

Retain the complete experimental results in the
supplementary full-transcript benchmark.

Do not prioritize the tested configuration for downstream
SOAP and FHIR processing.

This is a provisional configuration-specific decision,
not a general rejection of the model.

Final ASR selection remains pending the consolidated
comparison, clinical terminology/error analysis and
speaker attribution investigation.

No reserved evaluation consultations were used.

## 11. Remaining work

- Z.15: Consolidated expanded open-model comparison.
- Z.16: Clinical terminology and clinically relevant errors.
- Z.17: Speaker attribution investigation.
- Z.18: Research findings and justified ASR selection.