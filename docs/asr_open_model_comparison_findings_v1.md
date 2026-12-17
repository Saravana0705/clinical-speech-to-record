# Consolidated open-model ASR development benchmark — findings v1

Date: 17 December 2026  
Task: 1.9.4.20  
Status: Quantitative development comparison complete; clinical review and final selection pending.  
Purpose: AI-assisted internal technical research notes, not a submission-ready thesis or supervisor report. Researcher must verify and independently write submitted material.

## 1. Objective

Compare feasible open-weight ASR configurations for clinical speech-to-SOAP/FHIR pipelines using identical development recordings. Assess lexical accuracy, error composition, speaker differences, computational feasibility and temporal alignment. Determine candidates for further clinical-content review rather than select a model solely by WER.

## 2. Scope and configurations

PriMock57 simulated consultations: 12 development consultations (including five pilot cases), 24 separate doctor/patient recordings, 12,270.18 seconds of combined audio. The 45 reserved consultations were not scored. Speaker roles are supplied by the recording channels; this is not a diarization benchmark. Dataset commit: `cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5`.

| ID | Configuration | Experiment |
|---|---|---|
| B0 | Whisper small.en, CPU INT8 | `small_en_cpu_int8_words_v2` |
| O1 | Whisper large-v3, T4 FP16, previous-text conditioning disabled | `large_v3_gpu_fp16_words_dev_v1` |
| O2 | Parakeet TDT 0.6B v2, T4 FP32, 180 s core + 10 s context on each available side | `parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3` |
| O3 | Qwen3-ASR 1.7B, T4 FP16, forced aligner, V2 conversion | `qwen3_asr_1_7b_gpu_fp16_words_dev_v2` |

Large-v3 corrective configuration followed repetition observed in smoke testing. Parakeet chunking followed full-length memory failures; midpoint ownership removes overlapping chunk duplicates. Qwen V2 reconciles adjacent lexical boundaries when needed while retaining native evidence. Qwen 0.6B was excluded from the completed comparison after nonmonotonic timestamps in both full-length and chunked configurations; this is a practical stopping decision, not a universal model-quality conclusion. See individual experiment findings for pinned revisions and execution history.

## 3. Evaluation methodology

Primary: existing clear-interval scorer, unchanged. Exclude entire reference utterance intervals carrying uncertainty annotations and hypothesis word entries whose midpoint falls within excluded intervals. Apply existing normalization and spelling canonicalization. Align each speaker recording separately with jiwer 4.0.0; pool edit counts rather than averaging recording percentages. WER = 100 × (S+D+I)/reference words; CER analogous, with whitespace removed. Primary denominator: 9,893 words and 38,874 characters. Excluded annotated speaker time: 2,356.992 / 5,826.063 seconds (40.46%); this is not a fraction of total WAV duration.

Supplementary: retain all available reference lexical content, remove known annotation markers, and score all common-format word entries in stored order without evaluation-time timestamp filtering. Denominator: 16,446 words and 64,522 characters. This adds 6,553 words (66.24% relative to primary). Uncertain lexical content remains imperfect; missing speech cannot be recovered from annotation placeholders. The experiment changes both reference coverage and hypothesis filtering. It does not isolate timestamp effects, and upstream chunk reconstruction can still depend on timestamps.

## 4. Reproducibility checks

Local independent scoring reproduced four model totals, 48 consultation comparisons and 96 recording comparisons using the existing scorer. Reference and audio identity consistency passed. The supplementary run completed 96/96 comparisons. Scorer SHA-256 after LF normalization: `ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22`.

Uploaded consolidated archive: 17 files, ZIP integrity PASS. Chart archive: 29 files excluding directory entry; eight source CSV hashes and 28 image hashes independently matched the chart manifest. This archive review verifies saved evidence, not a new inference or independent clinical validation.

## 5. Primary accuracy

| Model | S | D | I | Errors | WER % | CER % | Relative WER reduction % |
|---|---|---|---|---|---|---|---|
| Small.en | 356 | 875 | 66 | 1297 | 13.1103 | 8.8002 | 0.0000 |
| Large-v3 | 374 | 670 | 209 | 1253 | 12.6655 | 8.8414 | 3.3924 |
| Parakeet | 293 | 829 | 160 | 1282 | 12.9587 | 8.7951 | 1.1565 |
| Qwen 1.7B | 400 | 425 | 281 | 1106 | 11.1796 | 7.3211 | 14.7263 |

Qwen has 191 fewer word errors than baseline, with 450 fewer deletions but 44 more substitutions and 215 more insertions. Parakeet has the fewest substitutions; baseline has the fewest insertions. Edit operations are alignment-dependent and insertions are not automatically hallucinations. Large-v3 improves WER but slightly worsens CER versus baseline.

## 6. Consultation-level variation

| Consultation | Small.en | Large-v3 | Parakeet | Qwen 1.7B |
|---|---:|---:|---:|---:|
| day1_consultation07 | 15.44 | 24.71 | 20.21 | 17.50 |
| day1_consultation08 | 16.78 | 14.63 | 15.57 | 16.91 |
| day1_consultation09 | 20.35 | 14.06 | 17.86 | 13.47 |
| day2_consultation07 | 19.45 | 14.88 | 16.90 | 11.16 |
| day2_consultation08 | 13.73 | 12.72 | 13.40 | 12.72 |
| day3_consultation04 | 15.56 | 17.84 | 15.56 | 16.60 |
| day3_consultation06 | 12.62 | 13.95 | 9.63 | 13.62 |
| day4_consultation02 | 7.40 | 9.25 | 8.38 | 9.37 |
| day4_consultation04 | 11.49 | 10.00 | 10.41 | 6.35 |
| day5_consultation02 | 7.71 | 7.14 | 7.60 | 6.01 |
| day5_consultation06 | 13.80 | 11.64 | 13.32 | 8.83 |
| day5_consultation08 | 6.28 | 7.29 | 7.92 | 8.11 |

Primary WER percentages above. Qwen improves over baseline in six of twelve consultations, despite leading pooled WER. Parakeet improves in eight (one tie), large-v3 in seven. Pooled accuracy and consistency of per-case improvement are different properties.

## 7. Speaker-level accuracy

Primary policy:

| Model | Role | Words | S | D | I | WER % | CER % |
|---|---|---|---|---|---|---|---|
| Small.en | doctor | 6082 | 167 | 366 | 23 | 9.1417 | 6.0552 |
| Small.en | patient | 3811 | 189 | 509 | 43 | 19.4437 | 13.5347 |
| Large-v3 | doctor | 6082 | 163 | 269 | 117 | 9.0266 | 6.4860 |
| Large-v3 | patient | 3811 | 211 | 401 | 92 | 18.4728 | 12.9039 |
| Parakeet | doctor | 6082 | 114 | 327 | 82 | 8.5991 | 5.6447 |
| Parakeet | patient | 3811 | 179 | 502 | 78 | 19.9160 | 14.2286 |
| Qwen 1.7B | doctor | 6082 | 157 | 256 | 118 | 8.7307 | 5.7341 |
| Qwen 1.7B | patient | 3811 | 243 | 169 | 163 | 15.0879 | 10.0582 |

Supplementary policy:

| Model | Role | Words | S | D | I | WER % | CER % |
|---|---|---|---|---|---|---|---|
| Small.en | doctor | 9874 | 378 | 745 | 139 | 12.7810 | 8.8442 |
| Small.en | patient | 6572 | 405 | 869 | 132 | 21.3938 | 15.2936 |
| Large-v3 | doctor | 9874 | 307 | 564 | 192 | 10.7656 | 7.6671 |
| Large-v3 | patient | 6572 | 373 | 790 | 129 | 19.6592 | 14.3510 |
| Parakeet | doctor | 9874 | 282 | 656 | 161 | 11.1302 | 7.3772 |
| Parakeet | patient | 6572 | 351 | 918 | 131 | 21.3025 | 15.6527 |
| Qwen 1.7B | doctor | 9874 | 331 | 495 | 161 | 9.9959 | 6.5950 |
| Qwen 1.7B | patient | 6572 | 449 | 334 | 168 | 14.4705 | 9.7442 |

Patient WER exceeds doctor WER for every configuration under both policies. Cause not established. Parakeet leads primary doctor WER; Qwen leads primary patient WER and both supplementary speaker-role WERs. Qwen full patient WER is 32.36% lower relative to baseline. Clinical importance requires separate review.

## 8. Statistical comparison

Paired consultation bootstrap: 10,000 resamples, seed 20261217, percentile 95% intervals, pooled baseline WER minus candidate WER in percentage points. Positive values favour candidate.

| Model | Macro WER % | Median % | SD pp | Wins | Ties | Losses | Improvement pp | CI low | CI high |
|---|---|---|---|---|---|---|---|---|---|
| Small.en | 13.3851 | 13.7681 | 4.5599 | 0 | 12 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Large-v3 | 13.1755 | 13.3373 | 4.8654 | 7 | 0 | 5 | 0.4448 | -1.7810 | 2.3064 |
| Parakeet | 13.0632 | 13.3589 | 4.2475 | 8 | 1 | 3 | 0.1516 | -0.9595 | 1.2101 |
| Qwen 1.7B | 11.7208 | 11.9397 | 4.0517 | 6 | 0 | 6 | 1.9307 | -0.1139 | 4.0763 |

All candidate intervals include zero. No statistically established superiority is claimed. Small development sample, possible shared-clinician dependencies and model tuning limit inference; intervals are exploratory and not adjusted for multiple comparisons.

## 9. Computational feasibility

| Model | Device | Precision | Inference min | RTF | Peak recorded GiB |
|---|---|---|---|---|---|
| Small.en | cpu | int8 | 68.3775 | 0.3344 | Not recorded |
| Large-v3 | cuda | float16 | 8.1143 | 0.0397 | Not recorded |
| Parakeet | cuda | float32 | 19.7339 | 0.0965 | 3.8919 |
| Qwen 1.7B | cuda | float16 | 19.8233 | 0.0969 | 7.9092 |

RTF = summed inference seconds / original audio seconds. Lower is faster. Large-v3 is fastest in the tested setup, not necessarily intrinsically fastest on identical hardware. Parakeet processed 13,390.18 seconds including overlap, with 980.91 seconds model-loading time and 3,971.75 seconds summed subprocess wall time; these are not additive independent components. Its recorded inference time excludes substantial overhead. Missing GPU memory measurements are not zero. CPU baseline remains useful for constrained deployment.

## 10. Timestamp quality

| Model | Items | Zero duration | Zero % | Over 2 s | Max s | Out of bounds |
|---|---|---|---|---|---|---|
| Small.en | 15107 | 308 | 2.0388 | 11 | 10.1400 | 0 |
| Large-v3 | 15412 | 27 | 0.1752 | 27 | 4.8200 | 0 |
| Parakeet | 15145 | 11 | 0.0726 | 5 | 9.0400 | 0 |
| Qwen 1.7B | 15926 | 1645 | 10.3290 | 229 | 73.7600 | 1 |

All completed configurations have zero invalid, nonmonotonic and overlapping pairs under the diagnostic checks. The >2-second threshold is exploratory, not a clinical standard. Common-format items are not necessarily equivalent tokenization units across models. Qwen has zero-duration and >2-second items in all 24 recordings; 88 items exceed 5 s, 28 exceed 10 s, four exceed 20 s and one exceeds 60 s. The stricter bounds diagnostic flags one 19 ms excess. These diagnostics do not measure actual word boundary accuracy against gold word alignments.

## 11. Targeted listening and native verification

| Consultation | Role | Word | Start s | End s | Duration s |
|---|---|---|---:|---:|---:|
| day5_consultation06 | Patient | So | 415.458 | 489.218 | 73.76 |
| day1_consultation08 | Patient | Okay | 389.790 | 423.630 | 33.84 |
| day1_consultation07 | Doctor | Right | 120.320 | 142.240 | 21.92 |
| day2_consultation07 | Patient | Okay | 422.562 | 443.842 | 21.28 |
| day5_consultation02 | Doctor | keep | 445.559 | 445.639 | 0.08 |

Researcher listening checks identified pauses and other speech within extreme intervals. All four extreme midpoints lie in same-speaker reference gaps. The final item ends 0.019 s beyond the 445.620 s recording; its midpoint is within an uncertainty-tagged reference interval. The researcher did not hear the word clearly; unsupported insertion is suspected but not established. All five native items matched converted timestamps and alphanumeric text. Internal forced-aligner cause remains unknown. Preserve originals; no sorting, clamping or manual correction. These selected examples are not a prevalence estimate.

## 12. Supplementary sensitivity analysis

| Model | S | D | I | Errors | WER % | CER % | WER change pp | CER change pp | Relative WER reduction % |
|---|---|---|---|---|---|---|---|---|---|
| Small.en | 783 | 1614 | 271 | 2668 | 16.2228 | 11.2938 | 3.1125 | 2.4936 | 0.0000 |
| Large-v3 | 680 | 1354 | 321 | 2355 | 14.3196 | 10.2058 | 1.6541 | 1.3644 | 11.7316 |
| Parakeet | 633 | 1574 | 292 | 2499 | 15.1952 | 10.5204 | 2.2365 | 1.7254 | 6.3343 |
| Qwen 1.7B | 780 | 829 | 329 | 1938 | 11.7840 | 7.7911 | 0.6044 | 0.4701 | 27.3613 |

WER ranking is unchanged: Qwen, large-v3, Parakeet, small.en. CER ranking changes among the other models. Qwen retains lowest WER and CER and has smallest increases across policies. Its full-transcript WER advantage over baseline is 4.4388 pp (27.36% relative); deletions fall from 1,614 to 829 (48.64%). This supports robustness of observed lexical ranking to the tested scoring policy, not independence from all timestamp effects or proof of clinical accuracy.

## 13. Research findings register

| ID | Finding | Evidence |
|---|---|---|
| RF-01 | Qwen leads primary pooled WER/CER | Primary model summary |
| RF-02 | Statistical superiority not established | Paired bootstrap intervals |
| RF-03 | Large-v3 fastest observed inference | Runtime comparison |
| RF-04 | Parakeet lowest zero-duration rate and fewest >2 s items | Timestamp summary |
| RF-05 | Qwen extreme intervals span speech gaps | Targeted reference and listening checks |
| RF-06 | One suspected unsupported item remains uncertain | Listening and reference review |
| RF-07 | Five selected anomalies preserved from native output | Native verification |
| RF-08 | Qwen leads supplementary WER/CER | Full model summary |
| RF-09 | WER ranking unchanged across policies | Policy comparison |
| RF-10 | Qwen smallest WER/CER increases | Full model summary |
| RF-11 | Lower deletion count drives Qwen advantage | Error composition |
| RF-12 | Qwen leads both roles in supplementary WER | Speaker summary |
| RF-13 | Lexical accuracy and temporal limitations coexist | Accuracy and timestamp evidence |

## 14. Selection considerations

Qwen 1.7B is the provisional lexical-accuracy leader, but temporal alignment may impair chronological dialogue reconstruction and evidence localization for SOAP. Large-v3 is a strong alternative given observed speed and fewer timestamp anomalies. Parakeet offers favourable timestamp diagnostics and primary doctor accuracy but chunking and overhead matter. Small.en is a reproducible CPU baseline. Retain all four in clinical-content assessment; prioritize Qwen and large-v3 for deeper investigation if resources require it. No arbitrary weighted score or final winner is assigned.

## 15. Limitations

- Development data used for configuration decisions; no independent held-out evidence yet.
- Simulated English consultations and known speaker channels limit generalization to real clinical recordings and mixed-channel diarization.
- Reference uncertainty and incomplete lexical annotations affect both policies.
- WER/CER do not establish preservation of medication names, doses, negation, symptoms or clinical meaning.
- Runtime and memory measurements differ in hardware, precision, frameworks and process lifecycle.
- Timestamp diagnostics and selected listening checks do not constitute gold alignment or independent clinical validation.
- Commercial API comparison and data-handling eligibility remain unresolved.

## 16. Next steps and decisions

Preserve exact analysis scripts and chart environment; commit internal findings. Resolve API data-handling eligibility before sending PriMock57 recordings to commercial services. Run eligible API candidates on the same development split. Define clinical-content review criteria from reference evidence before reviewing candidate errors (terminology, medication/dose, negation, symptoms, unsupported additions). Assess chronological reconstruction for downstream SOAP. Freeze justified open and API configurations and scoring policy before accessing the 45 reserved consultations. No final selection or held-out evaluation is claimed here.

## 17. Reproducibility references

Scripts: `src/evaluate_asr_development.py`, `src/consolidate_asr_development_benchmark.py`, `src/plot_asr_open_model_comparison.py`. Statistical, runtime, timestamp and supplementary analysis were executed via inline Python; permanent preservation is pending. Individual model findings and Qwen executed source snapshots provide configuration history. Results directory: `results/evaluation/asr_open_model_comparison_v1/`. Chart generation: Matplotlib 3.11.2, NumPy 2.4.6, PNG 300 DPI and SVG.

### Evidence files

- `benchmark_verification.json`
- `comparison_summary.json`
- `full_transcript_evaluation.json`
- `full_transcript_model_summary.csv`
- `full_transcript_per_consultation.csv`
- `full_transcript_per_recording.csv`
- `full_transcript_speaker_summary.csv`
- `model_summary.csv`
- `per_consultation_comparison.csv`
- `per_speaker_comparison.csv`
- `runtime_comparison.csv`
- `runtime_per_recording.csv`
- `speaker_role_summary.csv`
- `statistical_comparison.csv`
- `statistical_comparison.json`
- `timestamp_quality_per_recording.csv`
- `timestamp_quality_summary.csv`

### Figure index

- `charts/F01_primary_wer.png` (SVG counterpart available)
- `charts/F02_primary_cer.png` (SVG counterpart available)
- `charts/F03_policy_wer.png` (SVG counterpart available)
- `charts/F04_policy_cer.png` (SVG counterpart available)
- `charts/F05_primary_errors.png` (SVG counterpart available)
- `charts/F06_primary_speaker_wer.png` (SVG counterpart available)
- `charts/F07_consultation_heatmap.png` (SVG counterpart available)
- `charts/F08_bootstrap_intervals.png` (SVG counterpart available)
- `charts/F09_inference_runtime.png` (SVG counterpart available)
- `charts/F10_zero_duration.png` (SVG counterpart available)
- `charts/F11_full_errors.png` (SVG counterpart available)
- `charts/F12_full_speaker_wer.png` (SVG counterpart available)
- `charts/F13_real_time_factor.png` (SVG counterpart available)
- `charts/F14_long_timestamp_items.png` (SVG counterpart available)

### Archive provenance

- `asr_open_model_comparison_evidence_v1.zip` SHA-256: `401613d264021c4981824049f5fbc15058773502dcbff04702fdc60b0ec0e9aa`
- `charts.zip` SHA-256: `18c2aa1dd5e061b1d1442b42ea75ef2d703216372e03d1ab304674b656a8e286`

Eight chart input hashes and all 28 chart output hashes match the manifest.
