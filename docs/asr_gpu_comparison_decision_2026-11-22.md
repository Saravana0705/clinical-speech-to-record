# ASR GPU diagnostic comparison — personal research notes

Date: 2026-11-22. Sources: asr_gpu_comparison_v1_COMPLETE.zip and previous baseline/source records.
All 18 speaker word scores and all three pooled CER values were independently recomputed from the
saved normalized texts. All six case-run hashes and twelve speaker checkpoint files were verified.

## Decision

Retain the original CPU small.en baseline for completing the development SOAP pipeline.
Do not adopt medium.en as the default from this diagnostic result. Preserve it as a candidate with
an observed negation-phrase improvement. Do not change the existing ASR outputs or report.

## Results — three selected cases only

| Model/run | Reference words | S | D | I | Total errors | WER | CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CPU small.en int8 | 2,357 | 97 | 153 | 14 | 264 | 11.20% | 8.22% |
| GPU small.en float16 control | 2,357 | 101 | 157 | 19 | 277 | 11.75% | 8.05% |
| GPU medium.en float16 | 2,357 | 94 | 148 | 23 | 265 | 11.24% | 8.05% |

The established 12-case development baseline remains WER 13.11%, CER 8.80% under its provisional
clear-interval scoring policy. The table above does not replace those 12-case figures.

| Case | CPU small WER | GPU small WER | GPU medium WER |
| --- | ---: | ---: | ---: |
| day1_consultation07 | 15.44% | 15.70% | 13.26% |
| day3_consultation04 | 15.56% | 15.15% | 15.56% |
| day5_consultation08 | 6.28% | 7.47% | 7.92% |

Compared with GPU small, medium has 12 fewer word errors overall. That net improvement is driven by
Day1 (19 fewer errors), while Day3 has 2 more and Day5 has 5 more. It is not a consistent per-case win.
The original CPU run has one fewer pooled error than medium; precision/platform differences prevent
isolating model size from that comparison.

## Selected phrase outcomes

| Target | Original CPU small | GPU small | GPU medium |
| --- | --- | --- | --- |
| Local patient diabetes statement, Day1 | Truncated locally; diabetes appears elsewhere | Statement retained | Statement retained |
| Doctor no sputum, Day3 | that's beautiful | that's beautiful | no sputum |
| Patient salbutamol, Day5 | subatomic | subatomic | subatomic |

The user confirmed hearing no sputum in the Day3 source audio. The medium output therefore fixes
this selected phrase compared with the original reference/audio-confirmed mismatch. Other clinical
claims, including certainty and speaker attribution, have not been clinically validated by this analysis.
The Day1 result shows why recovery cannot be attributed only to model size: the GPU small control
also retains the statement. The earlier Day5 SOAP review flag identifies the medication name as unclear;
do not automatically replace it with a drug name or treat the reference-generated SOAP as ground truth.

## Runtime and reproducibility

Total GPU inference across six speaker WAVs: small 64.65 seconds; medium 113.39 seconds (about 1.75x).
Summed speaker recording duration is 3,709.14 seconds. RTF: small 0.01743; medium 0.03057.
These inference times exclude model download, environment setup and model loading. They are not a
guarantee for another platform/session or the total notebook wall time.

Runtime: Python 3.13.16, Tesla T4 GPU 0, float16; faster-whisper 1.2.1, CTranslate2 4.8.2,
huggingface-hub 1.33.0, PyAV 18.1.0, jiwer 4.0.0. CUDA library packages were recorded in runtime.json.
small.en revision: d1d751a5f8271d482d14ca55d9e2deeebbae577f.
medium.en revision: a29b04bd15381511a9af671baec01072039215e3.

These cases were selected after observing baseline errors. No generalisation claim, held-out accuracy
estimate or clinical safety claim follows. Reserved evaluation cases remain untouched.

## Next action

Prepare the seven non-pilot development reference/ASR input pairs, preserving the original CPU ASR
and 1.5-second grouping method. This is preparation only; no new inference or Kaggle session is needed.
Inspect the preparation manifest before creating the fixed Qwen2.5 14B V3 generation batch.
Keep the five existing pilot pairs intact. Broader support/citation/omission evaluation remains pending;
technical generation success will not establish semantic accuracy.
