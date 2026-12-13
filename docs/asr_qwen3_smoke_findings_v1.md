# Qwen3-ASR Smoke Experiment Findings V1

## 1. Objective

Evaluate the technical feasibility, transcription accuracy, computational requirements and clinical information preservation of Qwen3-ASR 1.7B and 0.6B before conducting the full development benchmark.

## 2. Experimental scope

- Dataset: PriMock57
- Case: day1_consultation08
- Split: Development
- Doctor audio duration: 466.2 seconds
- Patient audio duration: 466.2 seconds
- Combined audio duration: 932.4 seconds
- Speaker roles obtained from separate audio channels.
- The 45 reserved evaluation cases were not used.

## 3. Model configuration

| Component | Model revision |
|---|---|
| Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 |
| Qwen/Qwen3-ASR-0.6B | 5eb144179a02acc5e5ba31e748d22b0cf3e303b0 |
| Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 |

Execution settings:

- Backend: Transformers
- ASR toolkit: qwen-asr 0.0.6
- Device: Single NVIDIA Tesla T4 GPU
- Precision: FP16
- Language: English
- Maximum inference batch size: 1
- Maximum new tokens: 4096
- Context prompt: Empty
- Forced alignment: Enabled
- External audio chunking: Disabled
- Medical terminology hints: None
- Post-transcription correction: None

## 4. Technical feasibility

Both Qwen models successfully processed the complete doctor and patient recordings and generated timestamped transcription outputs.

All four native output files passed structural timestamp validation. No invalid, out-of-bounds, non-monotonic or overlapping timestamp items were identified.

The native results and reproducibility metadata were exported and verified using SHA256 hashes.

## 5. Computational performance

| Metric | Qwen 1.7B | Qwen 0.6B |
|---|---:|---:|
| Doctor inference time (s) | 67.95 | 55.37 |
| Patient inference time (s) | 24.95 | 22.48 |
| Total inference time (s) | 92.90 | 77.85 |
| Combined RTF | 0.0996 | 0.0835 |
| Peak allocated GPU memory (GiB) | 7.44 | 5.14 |

The 0.6B model required approximately 16.2% less inference time and 30.9% less peak allocated GPU memory.

Inference measurements include forced alignment but exclude model downloading and loading.

## 6. Common-format conversion

The Qwen native results contain full transcription text and forced-alignment timestamp items but do not provide native segment boundaries in the exported format.

A dedicated conversion and scoring script was implemented:

`src/score_qwen3_asr_smoke.py`

The conversion reconciles the original transcription text with the forced-alignment items while preserving original timestamps and lexical content.

All 2,191 timestamp items passed text reconciliation.

Synthetic speaker-level segments were created for word-level scoring. These segments are not intended for direct downstream SOAP generation.

The existing evaluation script was reused without modification.

Baseline reproduction: PASS.

## 7. Transcription accuracy

| Model | Reference words | S | D | I | Errors | WER (%) | CER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper small.en | 745 | 46 | 67 | 12 | 125 | 16.78 | 9.91 |
| Whisper large-v3 V3 | 745 | 38 | 49 | 22 | 109 | 14.63 | 8.54 |
| Parakeet TDT 0.6B v2 | 745 | 32 | 46 | 23 | 101 | 13.56 | 8.01 |
| Qwen3-ASR 1.7B | 745 | 43 | 63 | 20 | 126 | 16.91 | 9.98 |
| Qwen3-ASR 0.6B | 745 | 75 | 50 | 18 | 143 | 19.19 | 11.68 |

Qwen 1.7B produced one additional word error compared with the small.en baseline.

Qwen 0.6B produced 18 additional word errors compared with the baseline, with substitutions representing its main observed weakness.

## 8. Speaker-level evaluation

| Model | Doctor WER (%) | Patient WER (%) |
|---|---:|---:|
| Whisper small.en | 14.70 | 22.99 |
| Whisper large-v3 V3 | 12.37 | 21.39 |
| Parakeet TDT 0.6B v2 | 10.93 | 21.39 |
| Qwen3-ASR 1.7B | 14.52 | 24.06 |
| Qwen3-ASR 0.6B | 16.31 | 27.81 |

All five configurations achieved lower doctor WER than patient WER on this consultation.

This observation requires further investigation across the development dataset.

## 9. Clinical phrase investigation

Six previously audio-verified clinical phrases were compared across the five ASR configurations.

| Clinical phrase | Small.en | Large-v3 | Parakeet | Qwen 1.7B | Qwen 0.6B |
|---|---|---|---|---|---|
| Passing urine okay | No | No | No | No | No |
| Medical history (second mention) | No | No | No | Yes | No |
| Emollients | Yes | Yes | No | Yes | Yes |
| Paracetamol would not be helpful | No | Yes | Yes | Yes | Yes |
| Mother has hay fever | No | No | No | Yes | Yes |
| I don't smoke | No | No | No | No | No |
| Total preserved | 1/6 | 2/6 | 1/6 | 4/6 | 3/6 |

Both Qwen models preserved several clinically important terms despite achieving higher overall WER.

Qwen 1.7B preserved the highest number of selected phrases.

These phrases were selected for targeted error investigation and do not constitute a representative clinical accuracy metric.

## 10. Additional audio listening verification

Verification date: 2026-12-13.

### 10.1 Recreational drugs

The original reference phrase was confirmed through audio listening.

Qwen 0.6B incorrectly recognized recreational drugs as prescription drugs. This substitution changes the clinical meaning of the question.

### 10.2 It's just me

The reference phrase is contextually appropriate. However, the patient's accent and pronunciation make the phrase sound similar to "I just me".

A human listener may interpret the intended phrase using conversational context.

This example is classified as acoustically ambiguous. The original reference and calculated evaluation results are retained.

The example motivates investigation of contextual interpretation during downstream LLM benchmarking. Successful recovery of the intended meaning has not yet been demonstrated.

### 10.3 Hay fever

The doctor's occurrence of hay fever was confirmed through audio listening.

Both Qwen models incorrectly recognized this occurrence, despite correctly recognizing hay fever in the patient's family history.

## 11. Timestamp quality

| Model | Timestamp items | Zero-duration items | Percentage |
|---|---:|---:|---:|
| Parakeet TDT v2 | 1108 | 1 | 0.09% |
| Qwen 1.7B | 1087 | 155 | 14.26% |
| Qwen 0.6B | 1104 | 154 | 13.95% |

Zero-duration timestamps were retained without modification.

Their potential impact on midpoint-based clear-interval exclusion requires further investigation before final benchmarking.

## 12. Research findings

- Both Qwen models are technically feasible on a single Tesla T4 GPU for the tested consultation.
- The 1.7B model achieved better transcription accuracy than the 0.6B model.
- The 0.6B model required fewer computational resources.
- Neither Qwen model outperformed the small.en baseline in overall WER or CER on this case.
- Qwen 1.7B preserved more of the selected clinical phrases than the other evaluated configurations.
- Overall WER alone is insufficient to establish suitability for clinical transcription.
- Timestamp quality and conversational ambiguity require consideration alongside transcription accuracy.

## 13. Preliminary research decision

Retain both Qwen3-ASR models for the 12-case development benchmark.

Retain the existing small.en baseline, Whisper large-v3 V3 and Parakeet TDT 0.6B v2.

Do not eliminate candidates based solely on one smoke consultation.

No final ASR model selection has been made.

## 14. Limitations and remaining work

- Results are based on one development consultation.
- Clinical phrase selection is exploratory and non-representative.
- Inference frameworks, precision and alignment architectures differ across models.
- The effect of timestamp quality on interval-based scoring remains unresolved.
- Audio verification was performed by the researcher and does not constitute independent clinical validation.
- Downstream SOAP error propagation has not been evaluated for Qwen.
- Chronological segment reconstruction and reusable multi-case execution adapters remain to be implemented.

## 15. Reproducibility artifacts

Native archive:

`results/asr/archives/qwen3_asr_smoke_v1_NATIVE.zip`

Archive SHA256:

`33b1cc11806e02bea0e51d995fd0295c929808d493286db01ca0f45898904557`

Evaluation script SHA256:

`ee7a0dab90a097b6889defd74baea49a9b4c07d819d642e65151b78d361c4b22`

Conversion script SHA256:

`830033beb34d7213f9de244e8990922e43cd2364c87caee5efcb84552bfd7517`

Experiment IDs:

- qwen3_asr_1_7b_gpu_fp16_words_v1
- qwen3_asr_0_6b_gpu_fp16_words_v1

Executed notebook:

`notebooks/Kaggle_ASR_Qwen3_ASR_Smoke_V1_Executed.ipynb`

## 16. Conclusion

Both Qwen smoke experiments completed successfully. The results demonstrate differences between overall transcription accuracy, clinical phrase preservation, computational efficiency and timestamp quality.

Both Qwen configurations will be retained for the development benchmark to support a more representative and evidence-based ASR model selection.