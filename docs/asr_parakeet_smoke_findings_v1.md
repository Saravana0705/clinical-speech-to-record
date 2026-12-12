# Parakeet TDT 0.6B v2 - Smoke Test Findings

## 1. Objective

Investigate the technical feasibility and preliminary transcription accuracy of NVIDIA Parakeet TDT 0.6B v2 as an alternative to Whisper-based ASR configurations for English clinical consultations.

## 2. Experimental configuration

- Experiment ID: parakeet_tdt_0_6b_v2_gpu_fp32_words_v1
- Model: nvidia/parakeet-tdt-0.6b-v2
- Model revision: c00e38779b028d48624b08ab3d9909952db43901
- Framework: NVIDIA NeMo 3.0.0
- License: CC BY 4.0
- Hardware: Single NVIDIA Tesla T4
- Precision: FP32
- Batch size: 1
- Native word and segment timestamps: Enabled
- External audio preprocessing: None
- External audio chunking: None
- Medical vocabulary hints: None
- Post-transcription correction: None
- Development case: day1_consultation08
- Total audio duration: 932.4 seconds

## 3. Technical findings

- Model restoration and GPU inference completed successfully.
- Both doctor and patient recordings were processed at their original length.
- All seven input manifest files passed integrity verification.
- Native timestamps were successfully converted into the existing common ASR format.
- Existing Small.en baseline scores were reproduced using the unchanged evaluation script.
- One zero-duration word timestamp was retained without modification.
- A kernel restart occurred after doctor inference. The saved doctor result was preserved, and the model was restored before patient inference. The cause of the restart remains unknown.

## 4. Transcription accuracy

| Metric | Small.en CPU INT8 | Large-v3 V3 | Parakeet v2 |
|---|---:|---:|---:|
| Reference words | 745 | 745 | 745 |
| Substitutions | 46 | 38 | 32 |
| Deletions | 67 | 49 | 46 |
| Insertions | 12 | 22 | 23 |
| Total errors | 125 | 109 | 101 |
| WER (%) | 16.78 | 14.63 | 13.56 |
| CER (%) | 9.91 | 8.54 | 8.01 |

Parakeet achieved a relative WER reduction of 19.20% compared with Small.en and 7.34% compared with Large-v3 V3.

The improvement over Large-v3 V3 originated from the doctor recording. Both models produced 40 word errors in the patient recording.

## 5. Computational performance

| Metric | Large-v3 V3 | Parakeet v2 |
|---|---:|---:|
| Parameters | 1,550M | 600M |
| Precision | FP16 | FP32 |
| Total inference time (seconds) | 34.45 | 58.58 |
| Real-time factor | 0.0369 | 0.0628 |
| Peak allocated GPU memory (GiB) | Not measured | 10.057 |

Parakeet demonstrated full-length inference feasibility for this consultation. However, Large-v3 V3 achieved faster inference under the tested configurations.

The comparison involves different inference frameworks and numerical precision.

## 6. Clinical error analysis

Targeted listening verification was performed for six selected reference phrases.

All six reference phrases were confirmed to be audible and correct in the original recordings.

| Reference phrase | Small.en | Large-v3 V3 | Parakeet v2 |
|---|---|---|---|
| Passing urine | Incorrect | Incorrect | Incorrect |
| Medical history | Incorrect | Incorrect | Incorrect |
| Emollients | Correct | Correct | Incorrect |
| Paracetamol | Incorrect | Correct | Correct |
| Mother has hay fever | Incorrect | Incorrect | Incorrect |
| I don't smoke | Incorrect | Incorrect | Incorrect |

Despite achieving the lowest overall WER, Parakeet did not consistently preserve every clinically relevant term better than Whisper.

Errors involving medical terminology, family history and smoking status demonstrate the potential for clinically meaningful information loss during ASR.

## 7. Provisional research decision

Retain Parakeet TDT 0.6B v2 and Whisper large-v3 V3 for the full 12-case development benchmark.

Retain Small.en as the original baseline.

No final model selection is made based on this single consultation.

## 8. Limitations

- Evaluation covers only one development consultation.
- Selected clinical errors are exploratory examples, not a comprehensive clinical accuracy metric.
- Listening verification was performed by the researcher, not an independent clinical reviewer.
- GPU memory feasibility for longer consultations remains unverified.
- The cause of the kernel restart remains unknown.
- The impact on downstream SOAP generation has not yet been evaluated.
- A reusable multi-case Parakeet inference adapter remains to be implemented.
- The 45 reserved evaluation consultations have not been used.

## 9. Reproducibility

- Native result archive: parakeet_tdt_v2_smoke_v1_NATIVE.zip
- Archive SHA256: 9e04488009efea9e9a0293aadfd1485a791de55011e3bd7cc60cbfd59764d534
- Conversion and scoring script: src/score_parakeet_smoke.py
- Evaluation script: src/evaluate_asr_development.py
- Conversion implementation Git commit: 4f0f914
- Executed Kaggle notebook: Kaggle_ASR_Parakeet_TDT_V2_Smoke_V1_Executed.ipynb