# ASR open-model development comparison V5

Date: 23 December 2026

Status: Verified development benchmark checkpoint;
final model selection not frozen.

## 1. Research scope

- Dataset: PriMock57.
- Development consultations: 12.
- Doctor and patient recordings: 24.
- Total audio: 12,270.18 seconds (3.4084 hours).
- Discovery entries: 29, including the historical baseline.
- Primary benchmark configurations: 9.
- Full-transcript benchmark configurations: 10.
- Additional feasibility-only candidates: 2.
- Reserved evaluation consultations: 45, untouched.
- No manual transcript corrections were introduced.

## 2. Consolidated accuracy results

All values are percentages.

| Configuration | Primary WER | Primary CER | Full WER | Full CER |
|---|---:|---:|---:|---:|
| Whisper small.en | 13.11 | 8.80 | 16.22 | 11.29 |
| Whisper large-v3 | 12.67 | 8.84 | 14.32 | 10.21 |
| Parakeet TDT 0.6B v2 | 12.96 | 8.80 | 15.20 | 10.52 |
| Qwen3-ASR 1.7B | 11.18 | 7.32 | 11.78 | 7.79 |
| Cohere Transcribe 2.0 | 4.97 | 3.34 | 8.36 | 6.00 |
| Cohere Nano | 6.69 | 4.83 | 10.53 | 7.87 |
| MedASR | 47.38 | 34.95 | 51.85 | 38.89 |
| TranscribePsy2 0.6B | 6.44 | 4.39 | 9.32 | 6.71 |
| Granite TurboCTC 470M | 13.49 | 8.82 | 17.09 | 11.89 |
| Canary-Qwen 2.5B | N/A | N/A | 14.02 | 9.81 |

Primary reference coverage:
- 9,893 words.
- 38,874 characters.

Full-transcript reference coverage:
- 16,446 words.
- 64,522 characters.

The two policies differ in reference coverage and
hypothesis filtering. They are reported separately.

Canary-Qwen provides full recording text without validated
word timestamps; its primary scores are not applicable.

## 3. Statistical findings

- 81 pairwise comparisons.
- 36 primary-policy and 45 full-transcript comparisons.
- Paired bootstrap across 12 consultations.
- 10,000 resamples.
- Exploratory, unadjusted 95% confidence intervals.

Primary WER improvement relative to Whisper small.en:

| Candidate | Improvement (pp) | 95% CI (pp) |
|---|---:|---|
| Cohere Transcribe 2.0 | 8.1371 | 6.1959 to 10.2615 |
| TranscribePsy2 | 6.6714 | 4.6370 to 8.9080 |
| Cohere Nano | 6.4187 | 3.9199 to 9.0771 |
| Qwen3-ASR 1.7B | 1.9307 | -0.1139 to 4.0763 |

Cohere Transcribe 2 leads under both scoring policies.

Its primary WER advantage over TranscribePsy2 is
1.4657 percentage points, with an exploratory 95%
interval of 1.0839 to 1.9766.

The primary WER difference between TranscribePsy2
and Cohere Nano remains inconclusive.

These results apply to the development data. They do
not establish independent held-out performance or
clinical suitability.

## 4. Computational performance

| Configuration | Runtime (min) | RTF | Recorded GPU GiB |
|---|---:|---:|---:|
| Whisper small.en | 68.378 | 0.33436 | N/A - CPU |
| Whisper large-v3 | 8.114 | 0.03968 | Not recorded |
| Parakeet TDT v2 | 19.734 | 0.09650 | 3.892 |
| Qwen3-ASR 1.7B | 19.823 | 0.09693 | 7.909 |
| Cohere Transcribe 2.0 | 2.457 | 0.01201 | 6.960 |
| Cohere Nano | 1.371 | 0.00670 | 3.795 |
| MedASR | 13.629 | 0.06664 | N/A - CPU |
| TranscribePsy2 | 17.661 | 0.08636 | 3.986 |
| Granite TurboCTC | 28.194 | 0.13787 | N/A - CPU |
| Canary-Qwen | 19.958 | 0.09759 | 9.745 |

Cohere Nano has the lowest recorded processing time.
Cohere Transcribe 2 combines the lowest observed WER
with the second-lowest recorded processing time.

Hardware, framework, numerical precision and measurement
boundaries differ. Runtime and memory measurements must
not be interpreted as controlled architecture-level
speed comparisons.

## 5. Timestamp and output reliability

- 216 recording-model combinations have word-level
  structural timestamp diagnostics.
- Canary-Qwen word-timestamp assessment is N/A.
- Cohere Transcribe 2 and Nano have no zero-duration
  or overlapping word timestamp pairs.
- Qwen3-ASR 1.7B has 1,645 zero-duration words,
  approximately 10.33% of timestamp items.
- TranscribePsy2 has five zero-duration items and
  four overlapping pairs.
- Granite has 12,527 single-frame words out of 14,893
  timestamp items (84.11%), despite zero zero-duration
  words.
- One confirmed Granite boundary duplication retained.
- One confirmed Canary-Qwen unsupported repetition
  anomaly retained.
- VibeVoice mixed-audio and long-audio reliability
  limitations documented separately.

Structural timing checks are not equivalent to
independent word-alignment accuracy measurements.

## 6. Provisional candidate prioritization

Leading candidates for clinical terminology assessment:

1. Cohere Transcribe 2.0.
2. TranscribePsy2 0.6B.
3. Cohere Transcribe 2 Nano.

Qwen3-ASR 1.7B remains an additional architecture
comparison candidate.

All completed benchmark configurations are retained
in the quantitative evidence.

MedASR, Granite and Canary-Qwen are not prioritized
under their tested configurations.

No final winner is declared solely from WER or speed.

## 7. Evidence and reproducibility

Directory:
results/evaluation/asr_open_model_comparison_v5/

- 9 primary model summaries.
- 10 full-transcript model summaries.
- 216 primary recording-model comparisons.
- 240 full-transcript recording-model comparisons.
- 81 pairwise statistical comparisons.
- 240 computational recording-model comparisons.
- 216 word-timestamp recording-model comparisons.
- 19 figures in PNG and SVG formats.
- Input and output SHA256 verification passed.
- Historical V4 regression passed.

V4 is retained unchanged.

## 8. Next investigations

- Complete the remaining candidate feasibility decision.
- Clinical terminology and clinical error analysis.
- Speaker attribution and diarization feasibility.
- Final open-model selection and licence review.
- Eligible paid API benchmarking.
- Freeze configurations before reserved evaluation.

Research landscape:
docs/asr_system_landscape_working_v3.md

This document is an internal research reference,
not a submission-ready academic report.