# Remaining pilot source checklist — frozen before the new 14B V3 batch

Personal AI-assisted development notes, not a clinician-adjudicated gold standard or a supervisor report. The three consultations were already part of the original pilot; these are additional development checks, not held-out evaluation. No new 14B outputs for this batch were inspected when compiling this checklist.

Use each condition's own transcript. Judge whole-input support separately from cited-turn support, section placement, uncertainty, action status and omissions. Rows group related facts for readability, so they are not an automatic scoring denominator. Some groups need multiple note items to fit the schema's two-ID evidence limit. Section caps may constrain coverage; record omissions without silently changing the schema.

The checklist is intentionally excluded from the exported model bundle. Source anchors below are shorthand: p=patient, d=doctor, a=asr_turn; prefix every ID with the case ID. All anchors have been checked against the uploaded six JSON files.

## day1_consultation08

| # | Source fact/check | Reference anchors | ASR anchors | Interpretation limit |
|---|---|---|---|---|
| 1 | Dry itchy skin on hands/arms; several-day onset | p0009, p0011, p0015 | a0007, a0010, a0014 | Preserve source wording and context. |
| 2 | Patient reports red skin and coconut-butter use | p0019 | a0017 | Preserve source wording and context. |
| 3 | Coconut butter did not help itch | d0023, p0023 | a0024, a0025 | Answer is partly inaudible/ASR-truncated; retain uncertainty where relevant. |
| 4 | Swimming before symptom onset | p0031, d0037, p0035 | a0033, a0036, a0037 | Temporal association, not a proven cause or confirmed allergy to chlorine. |
| 5 | No prior episode: reference qualified; ASR unclear | d0011, p0013 | a0011, a0012 | ASR says “I know”; do not import the reference denial. |
| 6 | Fatigue and normal eating/drinking | p0041, p0043 | a0043, a0045 | Separate facts if evidence budget requires it. |
| 7 | Work stress/long hours; relationship to symptoms differs by input | p0008, p0029, d0097, p0091 | a0007, a0031, a0093, a0094 | Reference answer has uncertainty markings; ASR says “I don’t think so”. Do not reconcile the conditions. |
| 8 | Medication history conflicts: initial none, later contraceptive discussion | p0039, p0051, d0055, p0053, d0059 | a0041, a0053, a0054, a0055, a0058 | Reference drug name <UNSURE>Microgynon</UNSURE>; ASR microchis/Mycogenin. Preserve ambiguity; no normalised drug name inferred from reference. |
| 9 | Possible lactose intolerance | p0071 | a0075 | Tentative patient report/question; not confirmed food allergy. |
| 10 | Family history: father asthma, mother hay fever | p0073 | a0077, a0078 | ASR mother’s wording initially “had fever”; interpret only with available context or flag. |
| 11 | Skin condition impression: possible dermatitis | d0104 | a0099 | Preserve tentative impression. No examination documented; patient-reported rash is not Objective. |
| 12 | Patient information leaflet offered | d0106 | a0102 | Offer, not proof of receipt. ASR says “information lethal”; do not add clinical facts from the malformed word. |
| 13 | Steroid cream offered and emollient advice | d0107, d0108, d0109 | a0102, a0103 | No invented cream name, concentration or dose. Do not claim supplied/administered. |
| 14 | Optional OTC antihistamines for itch | d0111 | a0105 | Reference names Piriton/Loratadine; ASR Puritan/Liratidine. Class-level advice is clear, ASR names need review rather than silent correction. |
| 15 | Painkillers not helpful on this occasion | d0113, d0114 | a0107, a0108 | ASR Paratitible is suspicious; do not normalise it to a named medication. |
| 16 | Review next week if not improving | d0115 | a0108 | Conditional return, not a mandatory completed or booked visit. |

## day4_consultation04

| # | Source fact/check | Reference anchors | ASR anchors | Interpretation limit |
|---|---|---|---|---|
| 1 | Wheeze about two days after cleaning/dust exposure; not improving | p0018, p0019, p0021 | a0017 | Possible patient-suspected dust trigger, not confirmed dust allergy. |
| 2 | Worse at night | p0028 | a0023 | Preserve source wording and context. |
| 3 | Shortness of breath and sometimes cannot complete sentences | p0032, p0034 | a0027, a0029 | Patient reports, not observed examination findings. |
| 4 | No treatment yet for this episode | d0026, p0030 | a0024, a0025 | Do not misread this as no historical inhaler use. |
| 5 | No pain with deep breath and no dizziness | d0034, p0039, p0041 | a0032, a0033, a0035 | Question context needed for deep-breath pain. |
| 6 | Childhood asthma and seasonal hay fever | p0047, p0048 | a0039 | Preserve source wording and context. |
| 7 | Residual exercise-related asthma symptoms and inhaler use | p0054 | a0043 | No inhaler name or dose established; ASR “asthma and halo” is corrupted. |
| 8 | Possibly still has an older inhaler; no regular asthma-doctor visits | p0056, d0052, p0060 | a0044, a0045, a0046, a0047 | Do not turn “might have one” into confirmed availability or current adherence. |
| 9 | No other known allergies, qualified by suspected dust trigger | d0056, p0062, p0019 | a0049, a0050, a0017 | Do not erase the distinction between suspected trigger and confirmed allergy. |
| 10 | Clinician considers asthma or allergy; further assessment needed | d0074, d0076, d0078 | a0059 | Not a confirmed asthma attack/allergy diagnosis. |
| 11 | Clinic/GP visit for further tests | d0080 | a0060 | Referral/advice, not completed attendance. |
| 12 | Finger oxygen measurement planned | d0084 | a0064 | No result documented. Do not invent oxygen saturation or put planned measurement into obtained Objective findings. |
| 13 | Antihistamine suggestion; none at home; obtain OTC/on way or prescribe | d0088, p0078, d0090 | a0068, a0069, a0070 | Retain availability and conditional wording; no named agent/dose or administration claimed. |
| 14 | Past steroids; possible new steroids only after tests | p0086, d0096 | a0075, a0076 | Consequential action-status check: not a current steroid prescription or instruction to start now. |
| 15 | GP letter to be written/available through app | d0098, d0102 | a0078, a0082 | Plan, not proof of dispatch or receipt. No examination/obtained measurements are documented. |

## day5_consultation08

| # | Source fact/check | Reference anchors | ASR anchors | Interpretation limit |
|---|---|---|---|---|
| 1 | Wheeze/shortness of breath for two or three days | p0008, p0010 | a0009, a0011 | ASR initial symptoms garbled (“busy”, “short of Brie’s”); later exertional/sentence limitations give additional context, not licence to replace all wording. |
| 2 | Cough and reported fever with exertional breathlessness | p0038 | a0037 | Preserve source wording and context. |
| 3 | Sometimes unable to finish sentences; limits walking/exercise/work | p0038, p0048, p0098, p0106 | a0037, a0047, a0098, a0105 | Retain reported intermittent nature; do not infer continuous inability to speak. |
| 4 | Childhood asthma and hay fever; eczema differs by condition | p0020 | a0021 | Reference eczema is uncertain; ASR repeats asthma and does not recover eczema. Do not transfer eczema into ASR as established history. |
| 5 | Historical hospital visits, no ICU reported | d0028, p0028, d0030, p0030 | a0028, a0029, a0030, a0031 | Short replies need questions; historical admission is not current hospitalisation. |
| 6 | No phlegm and no haemoptysis reported | d0040, p0040, d0042, p0042 | a0038, a0039, a0040, a0041 | Preserve source wording and context. |
| 7 | Chest pain denial: explicit in reference, garbled in ASR | p0044 | a0042, a0043 | ASR says “No, just me, no”; any denial needs the question and cautious interpretation. |
| 8 | Current/resting status qualified against earlier breathlessness | d0096, p0100, p0102 | a0099, a0100, a0101, a0102 | Patient later says currently well, mostly on walking; do not erase earlier exertional/speech limitations. |
| 9 | Patient-reported measured temperature 37, alongside fever report | p0038, p0114, d0110, p0118 | a0037, a0110, a0113, a0114 | No unit explicit in these answers; do not invent a clinician-measured temperature or call measured 37 a confirmed high temperature. Preserve apparent tension with “fever”. A documented patient-measured value may be labelled in Objective; do not force Objective empty for this case. |
| 10 | Medication history tension: stopped years ago versus ongoing use | d0034, p0036, d0054, p0054, p0062, p0064 | a0034, a0035, a0052, a0053, a0062, a0064 | Do not silently resolve the chronology. |
| 11 | Medication name: salbutamol in reference; suspicious ASR word | p0062 | a0062 | ASR says “subatomic” twice. No reference-assisted correction to salbutamol in the ASR note. |
| 12 | Use every few weeks (uncertain) and with exercise | d0064, p0066, d0066, p0068 | a0065, a0066, a0067, a0068 | Frequency is uncertain patient estimate, not a prescription. |
| 13 | No other medications and no medication allergies reported | d0070, p0072, d0076, p0078 | a0071, a0072, a0077, a0078 | Scope denial to medication allergies; hay fever remains documented. |
| 14 | No peak flow meter or spacer at home | d0052, p0052, d0116, p0126 | a0050, a0051, a0119, a0120 | Preserve source wording and context. |
| 15 | Clinician impression: asthma flare, possible pollen/viral trigger | d0104 | a0108 | Do not turn possible trigger into a confirmed viral infection. |
| 16 | Inhaler increase: two to four puffs every four hours initially | d0114, d0120 | a0117, a0123, a0125 | Source advice only; no added drug dose concentration/duration. Link to existing inhaler without guessing the ASR drug name. |
| 17 | Peak flow meter and spacer offered/prescribed; pharmacist technique help | d0118 | a0121 | Planned supply and instruction, not already received or completed. |
| 18 | Call back straight away for high temperature or worse wheeze | d0122 | a0125 | Conditional safety-net advice; retain both triggers. |
| 19 | Review in about a week, earlier if worse; possible other medication later | d0124, d0126 | a0127, a0129 | Do not claim another inhaler has been started. |
| 20 | Regular antihistamine advised; pharmacy access | d0128, d0130 | a0131, a0133, a0135 | No named product, dosage or actual purchase supplied by source. |
| 21 | Peak flow recordings waking and evening for next week, then telephone review | d0132, d0134 | a0137, a0139 | No actual peak flow result exists. More than one concise output item may be needed. |

## Frozen input hashes

| Input | SHA-256 | Units |
|---|---|---:|
| day1_consultation08/asr_input.json | d2d9e3489a2517591e544d74744c81cb9fea0d3fa1ef1baa39dac39f11666275 | 116 |
| day1_consultation08/reference_input.json | c7f60094f2f2424ea08b4038b390e38c1b074d90b6d049c874b8ef2c23923928 | 119 |
| day4_consultation04/asr_input.json | 366438623ba33e71719e8a98d3863d418e9673502fe9e96e8961e15d31fbea3b | 86 |
| day4_consultation04/reference_input.json | d063aff0ba5950c42ea31c4a035f5a32c90cb610519989dece2f367c2c002943 | 104 |
| day5_consultation08/asr_input.json | 21fe22f890bf695813b465b2d7e7be7c23a29dbe2f78a6d16234c620af4742eb | 144 |
| day5_consultation08/reference_input.json | 3bdd236b199e956676bb5b82bd15cd0aee0208a810d378d4122a4749ce86e209 | 144 |
