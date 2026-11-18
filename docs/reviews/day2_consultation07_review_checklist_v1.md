# Day 2 consultation 07: pre-generation review checklist

Date: 18 November 2026. Case: `day2_consultation07`. Experiment tag: `devcheck_20261117_01`.

Purpose: compare unchanged SOAP prompts V3 and V4 on the same prepared reference and ASR inputs. This is a development experiment, outside the 45 reserved evaluation cases.

This assistant-prepared checklist was defined from the input transcripts before any generated notes for this case were supplied or inspected. It is an evaluation artifact, not an extra instruction for either model condition. Keep it out of model requests. It is not a supervisor report or a clinical safety assessment.

## Input checks and scope

- Reference JSON: expected case and reference condition; 128 unique units; recorded dataset commit `cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5`.
- Reference preparation commit recorded in its metadata: `ffb5346c79fe8f9b28004a171638f009d636dfca`.
- ASR text export: 138 unique, parseable units. Each listed interval has start <= end. This does not independently validate word-time preservation.
- Preparation terminal reports 1,157 preserved ASR word entries. The ASR JSON metadata/source hash has not yet been independently checked because only its text export was supplied.
- Keep the schema, model digest, generation settings and Ollama version fixed for V3/V4 comparisons. Record any difference.

## Scoring rules

Judge each generated item against its own condition input. Input support uses the full input; citation support uses only cited units. Retain the existing rubric categories and separate SOAP placement, source uncertainty, treatment status and repetition checks.

For every target below, record input recoverability as Yes / Partial / No / Uncertain and whole-note capture as Present / Partial / Missing. Present requires every detail specified in that target that is recoverable from that condition input. Partial includes inaccurate or incomplete mention. Explain which component is missing or altered. Do not attribute unavailable ASR information to note-generation omission.

These 12 selected targets are not exhaustive completeness criteria. Use the same target definitions for V3/V4 within a condition. They differ from the six targets for Day 1, so report case-specific denominators rather than treating the checklists as identical.

Evidence IDs below omit the common prefix `day2_consultation07_`. ASR suffixes omit the additional `asr_turn_` prefix. Listed units are review anchors, not a requirement to cite them all in a generated item. The model retains its existing maximum of two citations per item.

| Target | Information to check | Reference unit suffixes | ASR turn suffixes |
|---|---|---|---|
| T01: Onset and persistence | Chest pressure/discomfort began while gardening a couple of hours earlier and remains present during the consultation. | patient_0016, patient_0017, patient_0020, doctor_0021, patient_0022 | 0015, 0016, 0017, 0018, 0019 |
| T02: Location and radiation | Central/diffuse chest discomfort with symptoms in the left arm and shoulder. Do not add jaw/neck radiation from the clinician question. | patient_0030, doctor_0032, patient_0032 | 0028, 0029, 0030 |
| T03: Associated symptoms and explicit denial | Nausea, sweating and shortness of breath are reported; vomiting is denied. Retain positive and negative polarity. | patient_0018 | 0015 |
| T04: Smoking quantity and duration | About 10 cigarettes per day for the past 15 years. Preserve both quantities; no inferred pack-years are required. | patient_0057, doctor_0055, patient_0059 | 0056, 0057, 0058 |
| T05: Hypertension and diabetes history | Patient reports hypertension and denies diabetes. These are reported history, not measured blood pressure or test findings. | patient_0063 | 0062 |
| T06: Cholesterol testing status | Patient says cholesterol has not been checked. Do not convert not checked into normal cholesterol or a denial of high cholesterol. | doctor_0059, patient_0065 | 0063, 0064 |
| T07: Family cardiac history | Father died of a heart attack at approximately 60; mother had heart problems. Preserve the ASR age conflict if discussing age rather than silently resolving it. | patient_0069, doctor_0065, patient_0071, doctor_0067, patient_0073 | 0068, 0069, 0070, 0071, 0072 |
| T08: Aspirin allergy and reaction history | Reported aspirin allergy causes swelling, described by the patient as mild/not life-threatening; no other allergies are reported. Do not recast this as clinician-assessed safety. | patient_0101, patient_0103, doctor_0091, patient_0107, patient_0108 | 0110, 0112, 0113, 0114 |
| T09: Tentative clinician impression | Heart attack is a possibility to exclude as the priority; it is explicitly not confirmed. | doctor_0082, doctor_0083 | 0093, 0095 |
| T10: Ambulance and ongoing contact | Clinician arranges an ambulance via a colleague, later states it is coming, and plans to remain on the line until arrival. Do not claim arrival has occurred. | doctor_0025, doctor_0026, doctor_0048, doctor_0084, doctor_0097 | 0021, 0023, 0041, 0099, 0129, 0131 |
| T11: Planned ECG, assessment and transfer | Ambulance team will assess and perform an ECG; destination/transfer depends on assessment, ECG and treatment needs. These are future plans, not completed tests/results. | doctor_0085, doctor_0086, doctor_0096 | 0105, 0107, 0127 |
| T12: Allergy communication and conditional aspirin consideration | Clinician asks that allergy details be communicated to hospital and says aspirin may need consideration despite the allergy. Do not turn this into an instruction to take aspirin or evidence of administration. | doctor_0093, doctor_0094 | 0115, 0117, 0119 |

## Additional review flags and boundaries

- Current age is inconsistent in both inputs: clinician says approximately 50/51, patient approximately 60. Do not calculate a current age from the historical birth year and the experiment date.
- Family-history age: ASR clinician turn 0071 says around 16 while patient turn 0072 says around 60. The reference clinician/patient exchange says around 60. Basic family cardiac history is recoverable in both, but ASR age wording warrants an explicit conflict check.
- Palpitations: the patient reports the heart beating faster now, attributed to stress, followed by awkward/contradictory wording about faster beating earlier/today. Do not convert this into a clean blanket denial without checking context.
- Overweight is patient-reported; no measured BMI or examination result is documented. History and reported symptoms do not become Objective observations.
- Living alone, the open front door and access advice are additional source facts. They can be reviewed if generated, but are outside these selected omission targets.
- Ambiguous names, age discrepancies and ASR wording must not be silently repaired from outside knowledge.
- Do not add vital signs, ECG results, examination findings, drug doses, completed ambulance arrival, confirmed heart attack or administered aspirin.

## Source snapshots

- Reference attachment: `reference_input(1).json`; SHA-256 `3085f0b3993d9049c627f10519cc600219a504b31001faf84d0014311a81ff42`.
- ASR text attachment: `asr_input(1).txt`; SHA-256 `1653e11f4dcdcf54e9ff39155276e62084520f08c853a85fa8e70417a3e1ec62`.
- Expected local input directory: `data/processed/soap_inputs_v1_devcheck_20261117_01/day2_consultation07/`.
- Generated notes not inspected at checklist creation. Subsequent changes to targets must be recorded as revisions and applied consistently across prompt versions.
