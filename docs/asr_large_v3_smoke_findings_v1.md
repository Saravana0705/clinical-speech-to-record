# Whisper Large-v3 - Smoke Test Findings

Date: 2026-12-12

## Experiment

- Consultation: day1_consultation08
- Dataset partition: Development / Pilot
- Baseline: Whisper small.en CPU INT8
- Candidate: Whisper large-v3 GPU FP16
- Hardware: NVIDIA Tesla T4
- Technical validation: PASS

## Quantitative findings

| Metric | Small.en | Large-v3 |
|---|---:|---:|
| Overall WER | 16.78% | 39.33% |
| Overall CER | 9.91% | 31.73% |
| Doctor WER | 14.70% | 45.52% |
| Patient WER | 22.99% | 20.86% |
| Substitutions | 46 | 206 |
| Deletions | 67 | 50 |
| Insertions | 12 | 37 |

## Error investigation

- Overall WER deterioration originated from the doctor transcription.
- A repetitive generation loop was identified in the doctor transcript.
- The repeated phrase occurred 18 times in the normalized hypothesis.
- Clinically relevant diagnosis and treatment information was omitted.
- Zero-duration word timestamps increased substantially in the doctor transcription.

## Human listening verification

- Review date: 2026-12-12
- Reviewer: Thesis researcher
- Recording: day1_consultation08_doctor.wav
- Repetitive phrase in original audio: No
- Missing clinical content audible in original recording: Yes
- Audio clarity: Clear

## Research decision

Do not reject large-v3 based on a single development consultation.

Investigate the effect of previous-text conditioning through controlled experiments. Correct the withdrawn PyAV dependency separately.

Preserve all original experiment outputs.

## Limitations

- Only one consultation evaluated.
- Exact cause of repetition not established.
- Model size, hardware and precision differ between baseline and candidate.
- Listening verification was performed by the thesis researcher, not an independent clinical reviewer.
- Downstream SOAP and FHIR impact has not yet been experimentally evaluated.