# Deepgram Nova-3 Medical Development Benchmark

Date: 2026-12-26

## Objective

Evaluate a commercial medical ASR API against the
previously benchmarked ten open-model configurations.

## Experimental configuration

- Provider: Deepgram
- Requested model: nova-3-medical
- Returned model: medical-nova-3
- Model version: 2026-09-30.28661
- Endpoint region: Europe
- Model Improvement Program opt-out requested
- Reference-derived keyword prompting: None
- Development consultations: 12
- Role-separated recordings: 24
- Audio duration: 12270.18 seconds
- Reserved evaluation consultations used: 0

## Execution results

- Completed recordings: 24/24
- Strict technical passes: 23/24
- Additional lexical-eligible recording: 1
- Total recognized words: 15750
- Total request runtime: approximately 341.82 seconds
- Pooled real-time factor: approximately 0.02786
- Estimated API cost: USD 0.8862
- Final actual billed cost: not yet reconciled

Two incomplete upload attempts were preserved.
The runner connection timeout was increased from
10 seconds to 120 seconds.

One recording contained nonmonotonic word timestamps.
Its native response and original validation outcome
were retained. Separate lexical eligibility checks
allowed transcription scoring without modifying
the recognized words or timestamps.

## Timestamp quality

- Recordings with overlapping word timestamps: 18/24
- Overlapping adjacent word pairs: 41
- Nonmonotonic word starts: 1
- Zero-duration words: 0

Lexical eligibility does not establish suitability for
timestamp-dependent dialogue reconstruction.

Targeted listening review remains pending.

## Project-normalized lexical results

| Metric | Result | Rank |
| --- | ---: | ---: |
| WER | 12.3373% | 5/11 |
| CER | 7.8175% | 4/11 |

CER excludes whitespace consistently across models.

## External Omi reference scorer results

Repository revision:
00cf1f0530bb5f917c69b9edcc371a08aa433dc3

| Metric | Result | Error count | Rank |
| --- | ---: | ---: | ---: |
| WER | 7.8852% | 1299/16474 | 2/11 |
| Medical WER | 5.3952% | 43/797 | 1/11 |
| Named-drug error rate | 33.3333% | 14/42 | 1/11 |
| Medication-quantity error rate | 10.00% | 1/10 | Joint 1st |

Project-normalized WER and Omi WER use different
normalization protocols and reference denominators.

## Reproducibility

- Historical model regressions: 10/10 PASS
- Historical recording regressions: 240/240 PASS
- Combined recording evaluations: 264
- Frozen Omi reference board preserved
- Shared scoring profile verified
- Shared reference denominators verified
- Official scoring interfaces agree
- Existing ASR inference not repeated during scoring
- Native API responses retained locally

## Findings

Cohere Transcribe 2.0 achieved the lowest observed
general WER under both normalization protocols.

Deepgram achieved the lowest observed Omi medical
word and named-drug error rates.

However, its advantage over the best open models
corresponded to only three medical errors and one
named-drug error.

These results demonstrate a potential trade-off
between general transcription performance and
medical terminology recognition.

## Limitations

- Development-set comparison only
- Limited number of medication-related observations
- Automated clinical mention extraction and scoring
- No established statistical superiority
- No independent clinical validation
- Timestamp-dependent downstream performance pending
- Provider-side opt-out verification incomplete
- Account-specific contractual applicability not
  independently verified
- Actual billed cost reconciliation pending

## Decision

Retain Deepgram as a commercial comparison candidate.
Do not finalize the ASR model selection until the
remaining planned commercial benchmarking and
downstream feasibility assessments are considered.

The 45 reserved evaluation cases remain untouched.
