# Whisper Large-v3 - Controlled Corrective Experiment Findings

Date: 12 December 2026

## 1. Objective

Investigate the repetitive generation failure observed during the initial Whisper large-v3 smoke test and identify a suitable configuration for subsequent development benchmarking.

## 2. Experimental configurations

| Configuration | PyAV | Previous-text conditioning |
|---|---|---|
| V1 | 18.1.0 | True |
| V2 | 18.1.1 | True |
| V3 | 18.1.1 | False |

Common settings:

- Consultation: day1_consultation08
- Dataset partition: Development / Pilot
- Model: Systran/faster-whisper-large-v3
- Model revision: edaa852ec7e145841d8ffdb056a99866b5f0a478
- Hardware: NVIDIA Tesla T4
- Precision: FP16
- Language: English
- Beam size: 5
- Temperature: 0.0
- VAD: Enabled
- Minimum silence duration: 500 ms
- Word timestamps: Enabled
- Initial prompt: None

## 3. Quantitative results

| Metric | Small.en baseline | V1 | V2 | V3 |
|---|---:|---:|---:|---:|
| Reference words | 745 | 745 | 745 | 745 |
| WER (%) | 16.78 | 39.33 | 39.33 | 14.63 |
| CER (%) | 9.91 | 31.73 | 31.73 | 8.54 |
| Substitutions | 46 | 206 | 206 | 38 |
| Deletions | 67 | 50 | 50 | 49 |
| Insertions | 12 | 37 | 37 | 22 |
| Total word errors | 125 | 293 | 293 | 109 |

## 4. Research findings

### Dependency correction

Upgrading PyAV from 18.1.0 to 18.1.1 did not change the reported WER, CER or word error counts.

The dependency upgrade is retained to avoid using the withdrawn package version.

### Previous-text conditioning

Disabling previous-text conditioning reduced WER from 39.33% to 14.63%.

- Absolute WER reduction compared with V2: 24.70 percentage points.
- Relative WER reduction compared with V2: 62.80%.
- Relative WER reduction compared with small.en: 12.80%.

The results support the hypothesis that previous-text conditioning contributed to the observed generation failure.

### Clinical observations

The original repetition failure and clinical omissions were investigated through transcript comparison and human listening verification.

The corrected V3 transcript showed recovery of previously omitted clinical content. These observations require broader evaluation across the development dataset.

## 5. Research decision

Retain large-v3 V3 as the provisional configuration for development benchmarking.

Use PyAV 18.1.1 and disable previous-text conditioning.

No additional large-v3 tuning is planned at this stage. Proceed with other shortlisted ASR model families.

## 6. Reproducibility

- Implementation commit: a9fcd5e
- Original findings commit: b0e5513
- Notebook: Kaggle_ASR_Large_V3_Corrective_V2_V3.ipynb
- All three original result archives preserved locally.
- Technical validation passed for all three experiments.
- Original evaluation methodology retained.

## 7. Limitations

- Only one development consultation was evaluated.
- Results cannot establish general performance across the dataset.
- GPU run-to-run variability has not been independently quantified.
- Model, hardware and precision differ between the small.en baseline and large-v3.
- Clinical accuracy has not been independently validated.
- Downstream SOAP and FHIR improvements have not yet been measured.
- Final ASR model selection remains pending.
- Reserved evaluation consultations were not used.