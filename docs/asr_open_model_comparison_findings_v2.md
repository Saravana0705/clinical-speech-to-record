# ASR open-model comparison — development findings V2

**Date:** 19 December 2026  
**Status:** Internal research reference; exploratory development results, not final thesis text.  
**Scope:** Z.9 Cohere investigation and six-configuration consolidation.

## 1. Research motivation

The initial four-configuration benchmark was expanded in response to the supervisor’s request for a broader and more current open-model investigation before using paid ASR services. The objective is to identify a configuration suitable for clinical conversation transcription and downstream SOAP generation, rather than select a model solely from a public leaderboard. The original Whisper small.en baseline and V1 evidence remain unchanged.

The expanded comparison adds Cohere Transcribe 2.0 and Nano. The working decision is to continue the open-model investigation; commercial API benchmarking remains suspended. Public availability of the dataset does not by itself establish provider data-handling suitability.

## 2. Configurations and selection rationale

The six configurations represent distinct tested model/runtime combinations, not six controlled implementations on identical hardware. Cohere 2.0 and Nano were selected for investigation because their integrated word timestamp support, English verbatim transcription and different model sizes offered a useful accuracy/resource comparison. These selection details and the feasibility history below come from earlier project execution records, not from the numerical ZIP alone.


| ID | Configuration | Execution |
| --- | --- | --- |
| B0_Whisper_small_en | Small.en | CPU INT8 |
| O1_Whisper_large_v3 | Large-v3 | T4 FP16 |
| O2_Parakeet | Parakeet v2 | T4 FP32, 180 s core + 10 s overlap on each side |
| O3_Qwen3_ASR_1_7B | Qwen3 1.7B | T4 FP16, forced alignment |
| O18_Cohere_Transcribe_2 | Cohere 2.0 | T4 FP16, integrated alignment |
| O19_Cohere_Nano | Cohere Nano | T4 FP16, integrated alignment |

Qwen3 0.6B was excluded from the complete comparison after tested configurations failed timestamp monotonicity checks. This is a feasibility decision, not a measured accuracy ranking. Whisper large-v3 uses the corrective configuration with previous-text conditioning disabled. Parakeet uses chunking following full-recording memory failures.

## 3. Cohere technical feasibility

Earlier execution records identify the following pinned revisions:

- `CohereLabs/cohere-transcribe-2.0`: `e7a14c47621a0b2f905fe22e42f601ac0e218201`.
- `CohereLabs/cohere-transcribe-2.0-nano`: `d99838e261282b5198596c33d7a106ca66230ff0`.

Transformers 5.27.0, PyTorch 2.11.0+cu130, FP16 on GPU 0 (Tesla T4), English verbatim mode, native integrated alignment, no external chunking. The toolkit internally chunks audio. The T4 does not provide native BF16 support. Short-clip, full-consultation and longest-recording feasibility checks preceded full development execution. Both models completed 24 recordings. These environment and revision details should be checked against the saved executed notebook and native evidence before final reporting.

## 4. Experimental methodology

- PriMock57: 12 development consultations, including the five pilot consultations; 45 reserved evaluation consultations excluded.
- Separate doctor and patient recordings: 24 recordings per configuration, 144 model-recording comparisons per scoring policy. These are paired observations, not 144 independent consultations.
- Original audio duration per configuration: 12,270.18 seconds (204.503 minutes). Separate channels share the consultation timeline.
- WER = 100 × (substitutions + deletions + insertions) / reference words. CER uses analogous character edit counts, excluding whitespace. Scores pool edit counts rather than averaging recording percentages.
- Primary policy excludes entire uncertainty-tagged reference intervals and hypothesis words according to their timestamp midpoint; identical normalized reference text is verified across models. Reference coverage: 9,893 words and 38,874 characters. Excluded annotated speaker time: 2,356.992 of 5,826.063 seconds (40.46%); this is not 40.46% of total WAV duration.
- Supplementary policy `full_transcript_sensitivity_v1` removes known uncertainty annotation markers but retains available lexical reference content and all common-format hypothesis word entries in stored order, without scoring-time timestamp filtering. Coverage: 16,446 words and 64,522 characters. Both reference and hypothesis policies change, so this is not an isolated test of timestamp effects. Upstream reconstruction may still depend on timestamps.
- jiwer 4.0.0; scorer normalized-LF SHA256 `ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22`.

## 5. Primary results

Source: `model_summary.csv`. All rows use the same reference denominator.

| Model | S | D | I | Errors | WER % | CER % |
| --- | --- | --- | --- | --- | --- | --- |
| Small.en | 356 | 875 | 66 | 1297 | 13.1103 | 8.8002 |
| Large-v3 | 374 | 670 | 209 | 1253 | 12.6655 | 8.8414 |
| Parakeet v2 | 293 | 829 | 160 | 1282 | 12.9587 | 8.7951 |
| Qwen3 1.7B | 400 | 425 | 281 | 1106 | 11.1796 | 7.3211 |
| Cohere 2.0 | 254 | 113 | 125 | 492 | 4.9732 | 3.3416 |
| Cohere Nano | 310 | 130 | 222 | 662 | 6.6916 | 4.8310 |

Cohere 2.0 reduces WER by 8.1371 percentage points (62.07% relative) against small.en. Deletions decrease from 875 to 113 (87.09% fewer), while insertions increase from 66 to 125. Nano reduces WER by 6.4187 points (48.96% relative). Lower aggregate deletions do not establish preservation of clinically important facts.

## 6. Supplementary results

Source: `full_transcript_model_summary.csv`.

| Model | S | D | I | Errors | WER % | CER % | WER change pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small.en | 783 | 1614 | 271 | 2668 | 16.2228 | 11.2938 | 3.1125 |
| Large-v3 | 680 | 1354 | 321 | 2355 | 14.3196 | 10.2058 | 1.6541 |
| Parakeet v2 | 633 | 1574 | 292 | 2499 | 15.1952 | 10.5204 | 2.2365 |
| Qwen3 1.7B | 780 | 829 | 329 | 1938 | 11.7840 | 7.7911 | 0.6044 |
| Cohere 2.0 | 594 | 259 | 522 | 1375 | 8.3607 | 6.0011 | 3.3875 |
| Cohere Nano | 733 | 314 | 684 | 1731 | 10.5254 | 7.8733 | 3.8338 |

WER ordering is identical under both policies: Cohere 2.0, Nano, Qwen3, large-v3, Parakeet, small.en. CER ordering is not identical: Qwen3 narrowly beats Nano under the supplementary policy. Cohere 2.0 remains first on both metrics and reduces supplementary WER by 48.46% relative to baseline. Reference uncertainty remains a limitation.

## 7. Paired statistical analysis

10,000 paired consultation bootstrap replicates, seed 20261217, unadjusted 95% percentile intervals. Positive A−B WER difference favors B. Wins/losses/ties refer to B. These are exploratory intervals on development data, not confirmatory significance claims; no multiple-comparison adjustment. Source: `statistical_comparison.csv` and JSON.

### Primary policy

| A | B | A−B pp | 95% CI pp | B wins/losses/ties |
| --- | --- | --- | --- | --- |
| Small.en | Large-v3 | 0.445 | [-1.781, 2.306] | 7/5/0 |
| Small.en | Parakeet v2 | 0.152 | [-0.960, 1.210] | 8/3/1 |
| Small.en | Qwen3 1.7B | 1.931 | [-0.114, 4.076] | 6/6/0 |
| Small.en | Cohere 2.0 | 8.137 | [6.196, 10.261] | 12/0/0 |
| Small.en | Cohere Nano | 6.419 | [3.920, 9.077] | 11/1/0 |
| Large-v3 | Parakeet v2 | -0.293 | [-1.272, 0.970] | 4/8/0 |
| Large-v3 | Qwen3 1.7B | 1.486 | [0.153, 2.959] | 8/3/1 |
| Large-v3 | Cohere 2.0 | 7.692 | [5.930, 10.200] | 12/0/0 |
| Large-v3 | Cohere Nano | 5.974 | [4.791, 7.217] | 12/0/0 |
| Parakeet v2 | Qwen3 1.7B | 1.779 | [0.280, 3.231] | 7/5/0 |
| Parakeet v2 | Cohere 2.0 | 7.985 | [6.314, 9.840] | 12/0/0 |
| Parakeet v2 | Cohere Nano | 6.267 | [4.708, 7.971] | 12/0/0 |
| Qwen3 1.7B | Cohere 2.0 | 6.206 | [4.741, 7.877] | 12/0/0 |
| Qwen3 1.7B | Cohere Nano | 4.488 | [3.219, 5.895] | 12/0/0 |
| Cohere 2.0 | Cohere Nano | -1.718 | [-3.590, -0.694] | 0/11/1 |

### Full policy

| A | B | A−B pp | 95% CI pp | B wins/losses/ties |
| --- | --- | --- | --- | --- |
| Small.en | Large-v3 | 1.903 | [0.552, 3.353] | 9/3/0 |
| Small.en | Parakeet v2 | 1.028 | [0.365, 1.765] | 9/3/0 |
| Small.en | Qwen3 1.7B | 4.439 | [3.319, 5.686] | 12/0/0 |
| Small.en | Cohere 2.0 | 7.862 | [6.272, 9.232] | 12/0/0 |
| Small.en | Cohere Nano | 5.697 | [3.670, 7.854] | 12/0/0 |
| Large-v3 | Parakeet v2 | -0.876 | [-1.770, -0.086] | 3/9/0 |
| Large-v3 | Qwen3 1.7B | 2.536 | [1.385, 3.651] | 11/1/0 |
| Large-v3 | Cohere 2.0 | 5.959 | [4.474, 7.601] | 12/0/0 |
| Large-v3 | Cohere Nano | 3.794 | [2.931, 4.701] | 12/0/0 |
| Parakeet v2 | Qwen3 1.7B | 3.411 | [2.274, 4.399] | 12/0/0 |
| Parakeet v2 | Cohere 2.0 | 6.834 | [5.275, 8.197] | 12/0/0 |
| Parakeet v2 | Cohere Nano | 4.670 | [3.168, 6.248] | 12/0/0 |
| Qwen3 1.7B | Cohere 2.0 | 3.423 | [2.452, 4.337] | 12/0/0 |
| Qwen3 1.7B | Cohere Nano | 1.259 | [-0.403, 2.804] | 10/1/1 |
| Cohere 2.0 | Cohere Nano | -2.165 | [-4.315, -0.641] | 1/11/0 |

Cohere 2.0 has favorable intervals against every other configuration under both policies. It beats the baseline on all 12 consultations under both policies. Against Nano it wins 11 and ties one under primary scoring; wins 11 and loses one under supplementary scoring. Nano versus Qwen3 has a supplementary interval including zero. The primary baseline comparisons with large-v3, Parakeet and Qwen3 also include zero.

## 8. Speaker and consultation findings

Source: `speaker_role_summary.csv` and `per_consultation_comparison.csv`.

| Model | Doctor WER % | Patient WER % | Doctor CER % | Patient CER % | Best case WER % | Worst case WER % |
| --- | --- | --- | --- | --- | --- | --- |
| Small.en | 9.14 | 19.44 | 6.06 | 13.53 | 6.28 | 20.35 |
| Large-v3 | 9.03 | 18.47 | 6.49 | 12.90 | 7.14 | 24.71 |
| Parakeet v2 | 8.60 | 19.92 | 5.64 | 14.23 | 7.60 | 20.21 |
| Qwen3 1.7B | 8.73 | 15.09 | 5.73 | 10.06 | 6.01 | 17.50 |
| Cohere 2.0 | 3.42 | 7.45 | 2.11 | 5.47 | 2.22 | 10.17 |
| Cohere Nano | 5.18 | 9.11 | 3.86 | 6.51 | 3.45 | 16.86 |

Patient WER exceeds doctor WER for every configuration. Cohere 2.0 leads for both roles. Speaker labels originate from separate recordings; this is not automatic diarization or speaker attribution evaluation. Differences may reflect speech, recording and reference characteristics; causes are not established.

## 9. Computational efficiency

Source: `runtime_comparison.csv` and `runtime_timestamp_verification.json`.

| Model | Runtime s | Minutes | RTF | Audio speed × | Peak GPU GiB | Memory records |
| --- | --- | --- | --- | --- | --- | --- |
| Small.en | 4102.65 | 68.38 | 0.334360 | 2.99 | N/A / not recorded | 0 |
| Large-v3 | 486.86 | 8.11 | 0.039678 | 25.20 | N/A / not recorded | 0 |
| Parakeet v2 | 1184.03 | 19.73 | 0.096497 | 10.36 | 3.89 | 24 |
| Qwen3 1.7B | 1189.40 | 19.82 | 0.096934 | 10.32 | 7.91 | 24 |
| Cohere 2.0 | 147.40 | 2.46 | 0.012013 | 83.24 | 6.96 | 24 |
| Cohere Nano | 82.27 | 1.37 | 0.006705 | 149.15 | 3.79 | 24 |

Cohere batch wall-clock seconds (separate from recorded processing runtime): `{"O18_Cohere_Transcribe_2": 162.83942054199997, "O19_Cohere_Nano": 96.9788480139996}`. Parakeet processed 13,390.18 seconds including overlap (9.13% extra), accumulated 980.91 seconds model loading and 3,971.75 seconds subprocess wall time. These measures must not be added indiscriminately because timing boundaries may overlap. Runtime and memory measurements are descriptive; CPU/GPU, precision, chunking, loading and measurement boundaries differ. Missing memory is not zero. No monetary deployment cost or real-time streaming latency is established.

## 10. Timestamp quality

Source: `timestamp_quality_summary.csv`. Tolerance 1e-6 seconds; long-duration warning threshold strictly greater than 2 seconds.

| Model | Items | Invalid | Out of bounds | Zero | Zero % | Long | Max s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small.en | 15107 | 0 | 0 | 308 | 2.0388 | 11 | 10.14 |
| Large-v3 | 15412 | 0 | 0 | 27 | 0.1752 | 27 | 4.82 |
| Parakeet v2 | 15145 | 0 | 0 | 11 | 0.0726 | 5 | 9.04 |
| Qwen3 1.7B | 15926 | 0 | 1 | 1645 | 10.3290 | 229 | 73.76 |
| Cohere 2.0 | 16681 | 0 | 0 | 0 | 0.0000 | 7 | 19.95 |
| Cohere Nano | 16789 | 0 | 0 | 0 | 0.0000 | 15 | 14.83 |

All configurations have zero nonmonotonic and overlapping pairs under the existing checks. Cohere has no zero-duration or out-of-bounds entries, but long durations remain. Qwen3 has substantial zero-duration and long-duration anomalies. Structural validity is not semantic alignment accuracy; a long duration is a warning, not automatically an invalid timestamp. No timestamps were corrected for this analysis.

## 11. Qualitative investigation (earlier execution records)

Nano exhibited an extended repetition of “okay” on day1_consultation07 doctor recording. Earlier insertion diagnostics reported a 187-word insertion block and 252 total insertions under supplementary scoring. Listening to both channels around 649–691 seconds found the doctor pausing while the patient spoke. This is consistent with a repetition hallucination; its mechanism and clinical impact remain unestablished. Original outputs were retained. Long-duration Cohere word entries were also investigated in listening checks; some covered pauses or other speech. These observations are from prior manual review, not independently recoverable from the numerical ZIP. Consult the saved native evidence and listening review before citing them.

## 12. Research findings

1. Expanding the open-model investigation materially changed the provisional leader.
2. Cohere 2.0 leads both scoring policies and both speaker roles, with favorable exploratory paired intervals against all five alternatives.
3. Nano offers the shortest recorded processing runtime but has a documented repetition concern.
4. The two Cohere configurations form the observed accuracy–runtime Pareto frontier, subject to timing comparability limitations.
5. Reference coverage changes absolute error estimates; WER ranking remains stable here, but CER ranking does not fully agree.
6. Timestamp diagnostics and lexical accuracy provide complementary evidence; neither establishes clinical correctness.

## 13. Provisional research decisions

Retain Cohere 2.0 as provisional accuracy-oriented leader and Nano as a lightweight alternative. Retain all six configurations and original evidence for comparison. Do not select the final ASR model until further open-model investigation, clinical error review and speaker attribution feasibility are completed. Do not access reserved cases for tuning. Continue API suspension pending the research decision and applicable data-handling checks.

## 14. Limitations

Small development sample, simulated consultations, uncertainty-tagged references, model selection on development data, unadjusted intervals, potentially correlated consultations, heterogeneous hardware/timing, no systematic clinical terminology or negation/dose evaluation, no automatic speaker attribution benchmark, no measured downstream SOAP benefit for Cohere, no independent clinical validation claim. The 45 reserved cases remain outside this analysis. No general state-of-the-art or clinical deployment claim is justified.

## 15. Reproducibility and evidence

Local report directory: `results/evaluation/asr_open_model_comparison_v2/`. Historical V1 outputs retained. Scripts: `consolidate_asr_development_benchmark_v2.py`, `evaluate_asr_full_transcript_v2.py`, `analyze_asr_development_statistics_v2.py`, `analyze_asr_runtime_and_timestamps_v2.py`, `plot_asr_open_model_comparison_v2.py` under `src/`. Primary verification PASS; supplementary historical edit-count regression 6/6 PASS; runtime historical regression and Cohere evidence checks PASS according to execution records.

Earlier evidence: `cohere_feasibility_evidence_v2.zip`, `cohere_development_evidence_v1_COMPLETE.zip`, `notebooks/Kaggle_ASR_Cohere_Development_V1_Executed.ipynb`. These are local execution evidence; not reverified from the numerical archive. Keep raw transcripts and executed notebooks out of Git.

Visualization set: 17 PNG and 17 SVG figures, chart manifest; previous review accepted development charts with F10 axis/legend clarity and F14 missing-memory labels deferred to the next revision.

Numerical evidence archive SHA256: `1c49343140c12d54ba3f9c38183f1728fe6cb5fce0d5be53ca0e6c3e737ad078`. The following hashes were calculated directly from the uploaded archive.

| Report | SHA256 |
| --- | --- |
| benchmark_verification.json | `fd4610ce82c2129278b7fe07d6d96b2a8b3b1022ab49f9787c4d7dedfb21832b` |
| comparison_summary.json | `c60b0745269536ca509f8f9bd753ede602aef41f2e797f985709a34598f86a63` |
| full_transcript_evaluation.json | `517ad5a6e211fcf715d4b3fec85777c25c2f82f6fd2bdf7e5e7f527eb19284c7` |
| full_transcript_model_summary.csv | `472bc6bcaa12c0abbb3744bbf7d0f0790523d50af244a13247cc734cdebb3f96` |
| full_transcript_per_consultation.csv | `a90a81a28ad4a34ab550a5055feee3c086b5723abc65064780468d3629675b4f` |
| full_transcript_per_recording.csv | `2cf97ef94900fc57981f6f4d229c36845ef6730daff668a2c0563729085b2c6c` |
| full_transcript_speaker_summary.csv | `e51fdc38c141bd30b87c1924d85b7e2c88c145d0300545f1bccab378480bdc51` |
| model_summary.csv | `7c91d74eba3e13c8d4315028ddfd2070a6aa972fb101f685c637b664153e2beb` |
| per_consultation_comparison.csv | `1c2fecebfc5b02b34a93a71597fa4f262bb29e97d6ac29a9de9c3995540eb222` |
| per_speaker_comparison.csv | `6ea829d8eca4aa26eff5f2093105800b15120eb5212ca3d42c12d25a1fb458c7` |
| runtime_comparison.csv | `78bb92d25d2e231ff1c58eda813ec0c43468953d93c9c93220d55e5796f13684` |
| runtime_per_recording.csv | `59d89ffda3b21ad90c3f944bcac132e94594a1f49e8b2f14e54adefac5371a62` |
| runtime_timestamp_verification.json | `08d96a4b0fe7556b39923f096edfd5344b447629a4e256f2bb12e6585b94752b` |
| speaker_role_summary.csv | `45efe5b441255e469c72f2b5f091c9c295b2108d6addd86b57f06e6f3dbc8367` |
| statistical_comparison.csv | `7703207cb94f012d76bf39ea95e892184e04b8d8112323ccb7d7952da834a9ca` |
| statistical_comparison.json | `fb58fb92624adbbc12b37eb2f43e320cee619d3a30ad281bd4d078cc51677703` |
| statistical_model_summary.csv | `85b2ff6664fadccd1c6bb0c4b5dd8a1fdb836850acaf2b0f9ec655838a555771` |
| timestamp_quality_per_recording.csv | `1f205e0c2956deaad9cbd592f066869df9967f2f0b030da5a216d9a0dd941a39` |
| timestamp_quality_summary.csv | `03fdd8b3212a05038e0d7fe6e78ce356094a265fdb4f48e1ce306769043d47da` |

## 16. Next steps

- Complete expanded open-model survey and prioritize additional feasible recent or medically specialized configurations using verified model cards, licensing and resource requirements.
- Run smoke/long-recording checks before full development benchmarking; document failures and corrective settings.
- Extend the same paired scoring and clinical error analysis to new configurations; investigate mixed-audio speaker attribution separately.
- Freeze selection criteria and configurations before reserved evaluation; assess downstream SOAP error propagation and bounded FHIR generation.
- Update Git with scripts and internal findings only after checking staged files for sensitive content.

**Documentation boundary:** Numerical tables are extracted from the uploaded 19-report archive. Historical model setup and listening observations are carried forward from prior project records and require native evidence for independent verification. This document is an AI-assisted internal reference, not a report to submit to the supervisor.
