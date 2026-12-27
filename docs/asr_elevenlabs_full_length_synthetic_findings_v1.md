# ElevenLabs Scribe v2 Medical - Synthetic Feasibility V1

Date: 2026-12-27

## Objective

Assess short and full-length transcription feasibility,
native timestamp integrity, clinical terminology behaviour,
credit consumption and data-handling limitations before
PriMock57 development benchmarking.

## Configuration

- Requested model: scribe_v2_medical
- Returned model identifier and version: unavailable
- Language: English
- Timestamp granularity: word
- Diarization: disabled
- Audio event tagging: disabled
- no_verbatim: false
- Model training opt-out: observed in workspace settings
- Request logging: enabled
- Zero retention: not requested or verified
- PriMock57 audio submitted: no
- Reserved evaluation cases used: no

## Synthetic feasibility results

| Metric | 2 minutes | 15 minutes |
| --- | ---: | ---: |
| HTTP status | 200 | 200 |
| Reference words | 240 | 1881 |
| Substitutions | 7 | 61 |
| Deletions | 9 | 59 |
| Insertions | 1 | 10 |
| Diagnostic WER (%) | 7.0833 | 6.9112 |
| Diagnostic CER (%) | 6.5073 | 6.3180 |
| Real-time factor | 0.042380 | 0.017536 |
| Invalid timestamps | 0 | 0 |
| Nonmonotonic starts | 0 | 0 |
| Out-of-bounds timestamps | 0 | 0 |
| Zero-duration words | 0 | 2 |
| Overlapping words | 0 | 0 |
| Technical status | PASS | PASS |

Pooled reference words: 2121

Pooled substitutions: 68

Pooled deletions: 68

Pooled insertions: 11

Pooled word errors: 147

Pooled diagnostic WER: 6.9307%

## Error investigation

136 word-error operations were associated with numerical
and measurement-unit representation differences.

The remaining 11 operations involved insertion of the
word mellitus following type 2 diabetes.

The diagnostic WER was retained without model-specific
normalization or retrospective transcript correction.

The synthetic results must not be directly compared with
the PriMock57 development leaderboard.

## Timestamp investigation

The 15-minute response contained 1796 native word entries.

Two entries had zero duration:

- Word index 125: mellitus. at 60.560 seconds.
- Word index 890: mellitus. at 440.112 seconds.

Both entries were associated with the additional word
mellitus following type 2 diabetes.

This suggests a possible terminology expansion without
positive-duration alignment. Actual acoustic support
was not independently established.

Original transcripts and timestamps were preserved.

Lexical feasibility: PASS.

Strict positive-duration timestamp integrity: not achieved.

## Credit consumption

Credits used before synthetic experiments: 1916.

Credits used after the 2-minute experiment: 1983.

Credits used after the 15-minute experiment: 2483.

Observed credit differences:

- 2-minute recording: 67 credits.
- 15-minute recording: 500 credits.
- Total synthetic experiments: 567 credits.
- Remaining free-plan credits: 7517.

Estimated development consumption: approximately 6817
credits based on observed long-recording consumption.

Estimated remaining allowance: approximately 700 credits.

These are dashboard observations and estimates, not
itemized API billing records.

## Data handling

The workspace training opt-out setting was observed.

Training opt-out does not establish zero retention,
EU-only processing or dataset-specific authorization.

Provider-specific data-handling eligibility must be
resolved before PriMock57 recordings are submitted.

## Evidence

Inference script:

src/test_elevenlabs_full_length_synthetic.py

Evidence directory:

results/asr/api_full_length_synthetic_v1/elevenlabs

Evidence manifest:

synthetic_evidence_manifest_v1.json

Ten experimental evidence files were verified using
SHA256 against their previously observed hashes.

## Decision

Short and full-length synthetic feasibility: PASS.

ElevenLabs Scribe v2 Medical is a potential additional
commercial ASR benchmark candidate.

PriMock57 development inference remains pending the
dataset-specific data-handling decision.

No additional API inference was required for validation.
