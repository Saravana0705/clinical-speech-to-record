# Google Chirp 3 Full-Length Synthetic ASR Feasibility

Date: 2026-12-19
Purpose: Internal research reference
Status: Technical investigation completed

## 1. Objective

Assess Google Chirp 3 feasibility for longer recordings,
word-level timestamp generation and subsequent clinical
speech-to-record processing.

Only synthetic audio was submitted. No PriMock57 recordings
were submitted to Google Cloud.

## 2. Experimental configuration

- Provider: Google Cloud Speech-to-Text V2
- Requested model: chirp_3
- Endpoint: EU
- Language: en-GB
- Method: BatchRecognize
- Processing strategy: Standard batch
- Word timestamps: Enabled
- Automatic punctuation: Enabled
- Custom prompt: None
- Returned model version: Not available
- Recordings: 120 seconds and 900 seconds
- Evaluation: Diagnostic WER and CER

## 3. Quantitative results

| Metric | 2-minute | 15-minute |
|---|---:|---:|
| Reference words | 240 | 1881 |
| Substitutions | 11 | 85 |
| Deletions | 7 | 41 |
| Insertions | 0 | 306 |
| Total errors | 18 | 432 |
| WER (%) | 7.50 | 22.97 |
| CER (%) | 6.31 | 21.13 |
| Native word entries | 230 | 2118 |
| Invalid timestamps | 0 | 2 |
| Nonmonotonic starts | 0 | 3 |
| Out-of-bounds timestamps | 0 | 0 |
| Zero-duration words | 0 | 1 |
| Overlapping words | 0 | 3 |
| Billed duration (seconds) | 120 | 900 |
| Technical status | PASS | REVIEW |

Pooled diagnostic WER: 450 / 2121 = 21.22%.

## 4. Execution and recovery

The two-minute execution was interrupted by accidental
terminal closure. The existing completed cloud operation
was recovered without submitting a duplicate request.

The original client runtime was unavailable.

Provider operation interval: 287.883 seconds.
This is not equivalent to client request runtime.

The fifteen-minute execution completed normally.

Client request elapsed time: 94.479 seconds.
Upload elapsed time: 4.986 seconds.
Request real-time factor: 0.104977.

Both temporary cloud audio objects were deleted.

## 5. Research findings

### RF-GC01: Response representation

The duplicate native response representations were identical.
The parser did not concatenate both representations.

### RF-GC02: Provider formatting

The response contained provider-generated instructions
for number formatting. No custom prompt was supplied.

Number and unit formatting may contribute to lexical
differences without necessarily changing clinical meaning.

### RF-GC03: Billed duration

Both batch responses reported billed durations matching
their respective input audio durations.

### RF-GC04: Lexical performance

WER increased from 7.50% to 22.97% on the longer recording.

The increase was 15.47 percentage points.

Recording duration alone cannot be established as the cause
because recording content and repetition patterns also differ.

### RF-GC05: Repeated insertion blocks

The longer recording produced 306 inserted words.

Four insertion blocks were identified:
109, 109, 44 and 44 words.

Insertions accounted for 70.83% of total word errors.

The two 109-word blocks were identical.
The two 44-word blocks were identical.

### RF-GC06: Timestamp inconsistencies

Eight unique word entries were flagged.

Two negative-duration timestamps were identified.
The maximum observed backward start-time jump was
325.24 seconds.

Timestamp anomalies compromise uncertainty-interval
filtering and chronological transcript reconstruction.

### RF-GC07: Repeated passage comparison

Two 40-word passages starting at native word indices
1309 and 1617 contained identical text.

Identical start timestamps: 9.
Identical end timestamps: 8.
Timestamp pairs matching within 100 milliseconds: 9.

The first passage had a timestamp span of 17.84 seconds.
The second passage had a timestamp span of 181.68 seconds.

These are timestamp spans, not verified speaking durations.

### RF-GC08: Manual listening review

Three 35-second audio intervals were reviewed:

- 485 to 520 seconds
- 640 to 675 seconds
- 805 to 840 seconds

No unexpected speech repetition was observed.

The source contains intentional repeated clinical passages.
The review covered only selected intervals and does not
establish the underlying provider-side cause.

### RF-GC09: Cloud cleanup

Both temporary audio objects were successfully removed.

Final bucket verification:

- Location: EU multi-region
- Public access prevention: Enforced
- Uniform bucket access: Enabled
- Soft deletion retention: 0 seconds
- Remaining live objects: 0

Cloud object deletion does not independently establish
deletion of all provider-side processing data.

## 6. Billing evidence

Billing dashboard observed on 2026-12-19:

- Original free trial credits: EUR 273.17
- Remaining free trial credits: EUR 272.92
- Cloud Speech API aggregate usage cost: EUR 0.25
- Cloud Storage displayed cost: EUR 0.00
- Reported savings: EUR 0.25
- Net reported cost: EUR 0.00
- Remaining trial validity: 87 days

These are aggregate billing-account observations.
Individual request costs remain unverified.

## 7. Synthetic API comparison

| Provider | 2-min WER (%) | 15-min WER (%) | Pooled WER (%) |
|---|---:|---:|---:|
| Deepgram Nova-3 Medical | 2.92 | 2.50 | 2.55 |
| Azure MAI-Transcribe-2.5 | 6.25 | 5.79 | 5.85 |
| Google Chirp 3 | 7.50 | 22.97 | 21.22 |

Deepgram and Azure passed structural timestamp validation
on both synthetic recordings.

These results do not establish clinical ASR superiority.

## 8. Proposed model selection decision

Deprioritize the tested full-length Google configuration
because of repeated transcription content and severe
timestamp inconsistencies.

No further corrective Google experiments are planned
at this stage.

Retain Deepgram and Azure as provisional API candidates,
subject to data-handling eligibility.

This decision applies only to the tested configurations.
Alternative Google configurations were not evaluated.

## 9. Supervisor feedback and revised priority

The supervisor's response dated 2026-12-18 recognizes
the public availability of the dataset and requests
broader investigation of recent open-source ASR models
before proceeding with paid services.

Commercial API development benchmarking is suspended.

The immediate research priority is an expanded open ASR
landscape survey, justified candidate selection and
additional development benchmarking.

The supervisor's response is not treated as formal
institutional data protection clearance.

Provider-specific data-handling eligibility remains
unresolved.

## 10. Evidence and reproducibility

Runner:
src/test_google_chirp3_full_length_synthetic.py

Runner SHA256:
1da43e9971990c971bf547d6e013a46fc8285cfbbb81e51d82babbe04f08aa5c7

Experimental evidence:
results/asr/api_full_length_synthetic_v1/google/

Provider screenshots:
docs/provider_evidence/google/

Private supervisor correspondence and raw experimental
evidence are retained locally and excluded from Git.

The original native responses and evaluation results
were not modified during diagnostic investigation.

## 11. Limitations

- Only two synthetic recordings were evaluated.
- Synthetic performance cannot establish clinical accuracy.
- Exact acoustic timestamp alignment was not independently
  validated.
- The provider-side cause of repetition remains unknown.
- Individual request costs remain unverified.
- Returned model version remains unavailable.
- The recovered two-minute client runtime is unavailable.
- Provider data-processing eligibility remains pending.
- No PriMock57 audio was submitted to commercial APIs.
- The 45 reserved evaluation cases remain untouched.

This document is an internal AI-assisted research reference,
not a submission-ready thesis report.
