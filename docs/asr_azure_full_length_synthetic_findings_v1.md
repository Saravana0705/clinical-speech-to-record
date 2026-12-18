# Azure Full-Length Synthetic ASR Feasibility - Version 1

Assessment completed: 2026-12-18

Purpose: Internal technical research notes.

## 1. Objective

Assess the technical feasibility of Microsoft Azure
Speech for consultation-length clinical transcription.

Only synthetic recordings are used.

## 2. Input recordings

The same verified synthetic inputs used for Deepgram
were reused:

- 120-second synthetic clinical recording.
- 900-second synthetic clinical recording.

Both recordings use mono 16 kHz 16-bit PCM WAV audio.

Audio and reference SHA256 verification passed.

No PriMock57 recordings were submitted.

## 3. API configuration

- Provider: Microsoft Azure Speech.
- Region: North Europe.
- Requested model: MAI-Transcribe-2.5.
- API version: 2025-10-15.
- Language: English.
- Enhanced mode: enabled.
- Transcription style: verbatim.
- Word timestamps: enabled.
- Diarization: disabled.
- External chunking: none.
- Automatic retries: none.

The API accepted the requested configuration.

The response did not independently identify the
executed model or model version.

## 4. Implementation

Script:

src/test_azure_full_length_synthetic.py

Executed script SHA256:

8e95589c9624942693a87341116cc514f86e595b3dd22c28f781faa148c3c186

Python syntax validation passed.

Both synthetic input verification-only tests passed.

The script hash remained unchanged after execution.

## 5. Technical results

| Metric | 2-minute | 15-minute |
|---|---:|---:|
| HTTP status | 200 | 200 |
| Input duration (s) | 120 | 900 |
| Reported duration (s) | 120 | 900 |
| Request elapsed time (s) | 4.1261 | 8.5004 |
| Real-time factor | 0.034384 | 0.009445 |
| Reference words | 240 | 1881 |
| Native word entries | 230 | 1810 |
| Substitutions | 8 | 62 |
| Deletions | 7 | 47 |
| Insertions | 0 | 0 |
| Diagnostic WER (%) | 6.2500 | 5.7948 |
| Diagnostic CER (%) | 5.2457 | 4.7531 |
| Invalid timestamps | 0 | 0 |
| Nonmonotonic starts | 0 | 0 |
| Out-of-bounds timestamps | 0 | 0 |
| Zero-duration timestamps | 0 | 0 |
| Overlapping timestamps | 0 | 0 |
| Word/transcript consistency | True | True |
| Technical status | PASS | PASS |

## 6. Consolidated results

- Total audio duration: 1020 seconds.
- Total reference words: 2121.
- Total native word entries: 2040.
- Substitutions: 70.
- Deletions: 54.
- Insertions: 0.
- Total word errors: 124.
- Pooled diagnostic WER: approximately 5.8463%.
- Total request elapsed time: approximately 12.6266 seconds.
- Overall real-time factor: approximately 0.012379.
- Structural timestamp anomalies: zero.

The diagnostic evaluation uses lowercase ASCII
alphanumeric normalization, punctuation replaced
by spaces and collapsed whitespace.

## 7. Comparison with Deepgram

Both providers processed identical synthetic inputs.

| Metric | Deepgram | Azure |
|---|---:|---:|
| Total word errors | 54 | 124 |
| Pooled diagnostic WER (%) | 2.5460 | 5.8463 |
| Total request time (s) | 13.6065 | 12.6266 |
| Structural timestamp anomalies | 0 | 0 |
| Full-length technical feasibility | PASS | PASS |

Deepgram produced fewer word errors.

Azure completed the 15-minute request faster.

These observations apply only to the tested synthetic
recordings and individual API requests.

They do not establish clinical accuracy or general
performance superiority.

## 8. Billing and provider evidence

Azure dashboard review on 2026-12-18 showed:

- Accumulated December cost below EUR 0.01.
- Fast Transcription billing meter visible.
- North Europe billing location.
- Amount due: EUR 0.00.
- Remaining trial credits: EUR 182.31.
- Trial credit expiry: 28 days remaining.

The subscription-level metrics screenshot did not
contain a selected metric or verified request count.

The displayed aggregate cost cannot be attributed
to the two full-length transcription requests.

Actual request-level cost remains unknown.

Billing verification remains pending.

No paid subscription upgrade was performed.

## 9. Research findings

RF-AZ01:

Azure processed both synthetic recording lengths
without external chunking.

RF-AZ02:

The 900-second recording exceeds the longest
individual development recording.

RF-AZ03:

Both returned durations matched the input durations.

RF-AZ04:

No structural timestamp anomalies were detected
across 2040 native word entries.

RF-AZ05:

Both requests completed substantially faster
than their corresponding audio durations.

RF-AZ06:

The requested MAI-Transcribe-2.5 configuration was
accepted, but the executed model identity and version
were not independently returned.

RF-AZ07:

Trial credits remain available, but actual costs
for the full-length requests have not been verified.

## 10. Limitations

Synthetic speech does not represent the acoustic
complexity of natural clinical consultations.

Diagnostic WER and CER cannot be directly compared
with the primary PriMock57 benchmark results.

Request elapsed time includes communication overhead.

Structural timestamp validity does not establish
accurate temporal alignment.

Aggregate billing evidence does not establish
request-level cost.

The executed model identity remains unverified.

Commercial dataset-processing eligibility remains
unresolved.

## 11. Evidence preservation

Evidence directory:

results/asr/api_full_length_synthetic_v1/azure/

The original ten API evidence files and three
dashboard screenshots were preserved.

A separate aggregate provider verification record
was created.

Original automated summaries remain unchanged.

The results directory is excluded from Git.

## 12. Decision

Technical full-length synthetic feasibility: PASS.

Actual billing verification: PENDING.

Retain the Azure MAI-Transcribe-2.5 requested
configuration as an API benchmark candidate.

No final ASR model selection is made.

No PriMock57 recordings have been submitted to Azure.

The 45 reserved evaluation cases remain untouched.

## 13. Next steps

- Complete Google Cloud Chirp 3 full-length testing.
- Consolidate API feasibility findings.
- Recheck Azure billing after usage data updates.
- Resolve provider and institutional eligibility.
- Prepare common-format API benchmark conversion.
- Benchmark development recordings only after
  processing eligibility has been resolved.

## 14. Supplementary resource-level usage verification

Additional Azure dashboard evidence was collected
on 2026-12-18.

Resource: clinical-asr-benchmark-speech.

Metric: Total Calls.

Aggregation: Sum.

Time range: Last 24 hours.

Granularity: 5 minutes.

The dashboard displayed two calls at approximately
01:12 local time (UTC+01:00) on 2026-12-18.

The aggregate call count matches the two successful
full-length synthetic transcription requests.

This provides supplementary provider-side usage
evidence.

The original subscription-level metrics screenshot
and verification record remain preserved.

Additional evidence:

- azure_resource_metrics_v1.png
- provider_resource_metrics_verification_v1.json

RF-AZ08:

The provider resource-level dashboard independently
reported two API calls, consistent with the number
of full-length synthetic requests.

Aggregate call count verification: PASS.

Individual request-level attribution remains
unverified.

Actual billing and executed model identity remain
unverified.

Commercial dataset-processing eligibility remains
pending.
