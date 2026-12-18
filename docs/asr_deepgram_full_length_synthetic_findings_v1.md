# Deepgram Full-Length Synthetic ASR Feasibility - Version 1

Date: 2026-12-17

Purpose: Internal technical research notes.

## 1. Objective

Evaluate whether Deepgram Nova-3 Medical can process
recordings of lengths representative of the PriMock57
development dataset.

This assessment uses synthetic audio only.

## 2. Input recordings

Two synthetic clinical recordings were prepared:

- synthetic_clinical_2min_v1: 120 seconds.
- synthetic_clinical_15min_v1: 900 seconds.

Both recordings use:

- WAV format.
- 16000 Hz sampling rate.
- Mono audio.
- 16-bit PCM encoding.

Audio and reference SHA256 hashes were verified
against the synthetic input manifest.

Both recordings were manually checked by listening.

No PriMock57 audio was used.

## 3. API configuration

- Provider: Deepgram.
- Endpoint: https://api.eu.deepgram.com/v1/listen
- Requested model: nova-3-medical.
- Returned model: medical-nova-3.
- Model version: 2026-09-30.28661.
- Model UUID: 385ae54b-a2b0-4f94-983e-e65ca8fd8e33.
- Language: English.
- Method: synchronous prerecorded transcription.
- MIP opt-out: true.
- Punctuation: true.
- Smart formatting: false.
- Filler words: true.
- Diarization: false.

The same model identity was returned for both tests.

## 4. Implementation

Script:

src/test_deepgram_full_length_synthetic.py

Executed script SHA256:

d766704422c539524d65a9a1063470933c79d1324cea013511da66f170304861

Python syntax validation passed.

Both synthetic input verification-only tests passed
before API execution.

## 5. Technical results

| Metric | 2-minute | 15-minute |
|---|---:|---:|
| HTTP status | 200 | 200 |
| Input duration (s) | 120 | 900 |
| Reported duration (s) | 120 | 900 |
| Request elapsed time (s) | 3.3814 | 10.2252 |
| Real-time factor | 0.028178 | 0.011361 |
| Reference words | 240 | 1881 |
| Native word entries | 233 | 1833 |
| Substitutions | 3 | 23 |
| Deletions | 4 | 24 |
| Insertions | 0 | 0 |
| Diagnostic WER (%) | 2.9167 | 2.4987 |
| Diagnostic CER (%) | 1.3280 | 1.3389 |
| Invalid timestamps | 0 | 0 |
| Nonmonotonic starts | 0 | 0 |
| Out-of-bounds timestamps | 0 | 0 |
| Zero-duration timestamps | 0 | 0 |
| Overlaps | 0 | 0 |
| Technical status | PASS | PASS |

Both tests returned complete reported audio durations.

Word-entry text matched the returned transcript under
the diagnostic normalization policy.

## 6. Diagnostic evaluation policy

The synthetic diagnostic evaluation uses lowercase
ASCII alphanumeric normalization, punctuation replaced
by spaces and collapsed whitespace.

These WER and CER values are technical diagnostics.

They are not directly comparable with the PriMock57
development benchmark because the dataset, reference
content and evaluation policy differ.

## 7. Provider dashboard verification

Both requests were reviewed in the Deepgram dashboard.

Verified:

- Successful HTTP status.
- Audio duration.
- Model UUID.
- Synchronous processing.
- MIP opt-out enabled.
- Filler words enabled.
- Punctuation enabled.
- Actual API usage cost.

The 2-minute request ID was visually verified.

The shared 15-minute dashboard screenshot has its
request ID redacted. Its correspondence was assessed
using the displayed duration, request time and model.

The original automated summaries were preserved.

Separate provider verification JSON files were created.

Both verification JSON files passed read-only checks
against the original summaries and screenshot hashes.

## 8. Cost assessment

- 2-minute recording: USD 0.00867.
- 15-minute recording: USD 0.06500.
- Total audio duration: 1020 seconds.
- Total actual usage cost: USD 0.07367.

Observed hourly rate based on the 15-minute request:

USD 0.26 per audio hour.

Estimated development benchmark cost:

3.408383 audio hours x USD 0.26 = approximately USD 0.89.

Estimated reserved evaluation benchmark cost:

13.861467 audio hours x USD 0.26 = approximately USD 3.60.

Estimated entire dataset cost:

17.269850 audio hours x USD 0.26 = approximately USD 4.49.

Estimates exclude retries and possible pricing changes.

## 9. Evidence preservation

Evidence directory:

results/asr/api_full_length_synthetic_v1/deepgram/

Fifteen evidence files were confirmed.

Evidence includes:

- Native API responses.
- Request metadata.
- HTTP response metadata.
- Transcripts.
- Automated technical summaries.
- Provider dashboard screenshots.
- Manual provider verification records.

Both screenshot integrity checks passed.

Both original summary integrity checks passed.

The results directory is excluded from Git.

## 10. Research findings

RF-DG01:

Deepgram successfully processed both synthetic recording
lengths without external audio chunking.

RF-DG02:

The 900-second synthetic recording exceeds the longest
individual recording in the development subset.

RF-DG03:

No invalid, nonmonotonic, overlapping, zero-duration
or out-of-bounds word timestamps were detected.

RF-DG04:

Both requests completed substantially faster than the
corresponding audio durations.

RF-DG05:

Observed API usage costs indicate financial feasibility
for the planned development and evaluation benchmarks.

RF-DG06:

The requested medical model identity was confirmed
through returned API metadata.

RF-DG07:

MIP opt-out was confirmed through provider dashboard
evidence for both requests.

## 11. Limitations

The recordings contain synthetic speech rather than
natural clinical conversations.

The results do not establish clinical transcription
accuracy or superiority over other ASR systems.

Request execution time includes API communication
and is not an isolated model inference measurement.

The absence of structural timestamp anomalies does
not establish timestamp alignment accuracy.

MIP opt-out does not independently establish zero
retention or contractual processing eligibility.

The assessment does not establish reliability across
all possible recording lengths or repeated requests.

## 12. Decision

Technical full-length synthetic feasibility: PASS.

Financial feasibility: PASS at the observed rate.

Retain Deepgram Nova-3 Medical as an API candidate.

PriMock57 processing eligibility remains pending.

No final ASR model selection is made.

No PriMock57 recordings have been submitted to Deepgram.

The 45 reserved evaluation cases remain untouched.

## 13. Next steps

- Complete Azure full-length synthetic testing.
- Complete Google Cloud full-length synthetic testing.
- Resolve outstanding provider data-handling questions.
- Obtain institutional clarification.
- Prepare the common-format API benchmark implementation.
- Execute dataset benchmarking only after eligibility
  requirements have been resolved.
