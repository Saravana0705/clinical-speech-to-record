# November baseline decisions — personal research notes

Updated 2026-11-22. These are working research records, not a submitted progress report.
Write the supervisor update in your own words from the underlying evidence.

## Decisions and current evidence

| Area | Evidence | Current decision / limit |
| --- | --- | --- |
| Dataset split | 12 development cases, including 5 pilot; 45 reserved evaluation cases | Keep the split fixed; reserved cases remain outside tuning |
| ASR baseline | All 12 development cases transcribed and scored; 24 speaker rows; five pilot scores reproduce | Retain pinned small.en CPU int8 baseline |
| Aggregate ASR result | 1,297/9,893 word errors, WER 13.11%; 3,421/38,874 character errors, CER 8.80% | Provisional clear-interval performance, not whole-consultation or clinical accuracy |
| Scoring coverage | 40.46% of annotated speaker-time excluded under whole-tagged-interval policy | Report the coverage limitation explicitly; do not interpret all excluded time as unintelligible |
| Timestamp spot-check | User reports all four selected windows aligned after rechecking the Day1 doctor window | Retain timestamps; limited sample does not establish all-case alignment |
| SOAP baseline | Paired reference/ASR 14B V3 outputs available for the five pilot cases | Provisional research baseline; all 12 SOAP cases are not complete |
| Prompt and grounding experiments | V6 and second-pass grounding did not consistently improve the checked cases | Keep experimental variants archived; do not adopt as defaults |
| SOAP technical validation | Schema and provenance checks pass on retained experiment outputs | Support, citation correctness and omissions need separate evaluation |
| FHIR initial design | Narrative document mapping; Composition, Patient, Practitioner synthetic fixture | Initial design milestone complete; actual reviewed-source export is not implemented |
| Official synthetic validation | HL7 Validator 7.0.6, core R4 4.0.1: V2 retry exit 0, no errors/warnings, one All OK information item | Successful validation of this synthetic fixture only |
| Git checkpoint | User screenshot shows corrected fixture committed as 4072fb6 and clean status | Preserve this checkpoint and validation evidence |

## ASR error-pattern analysis

From the saved normalized texts, jiwer 4.0.0 reproduces S=356, D=875, I=66.
The exact filler lexicon in this analysis is: uh, um, erm, er, hmm, mm, mhm.
411 deleted tokens match this lexicon: 46.97% of deletions and 31.69% of all word errors.
Examples include um (235 deletions), uh (148), hmm (13) and mm (12).
This does not imply that the remaining errors are clinically important, or that every filler mismatch is harmless.
Repeated substitutions also include spelling/representation variants such as doctor/dr and fifty/50.
Some pairs can be influenced by alignment choices; inspect context before assigning causes or clinical severity.

Do not remove fillers or add number normalization retrospectively to replace the frozen baseline result.
If a future sensitivity metric is useful, define and label it separately and retain the original result.
The error-pattern files are descriptive and do not establish factual SOAP support or clinical safety.

## Evidence to preserve

- results/evaluation/asr_development_clear_intervals_spelling_v2/ and its full result ZIP.
- Original ASR and reference inputs; model/configuration hashes; all baseline SOAP outputs.
- FHIR V1 and V2 attempts, including fhir_r4_synthetic_validation_v2_retry1.zip.
- Executed Kaggle notebooks and COMPLETE result archives in a permanent private backup.
- Validator JAR/hash and its runtime/package logs; do not add the large JAR to Git.

FHIR V2 input SHA256: f75244d0eaa94aa9263cfbb29e0a44681c3d5a79b6ecda196af7fd946d3d6359.
Validator JAR SHA256: 2686590539f0b3ba7683149b25d78249f6886c04e2c326e884c5049d8947df89.

## Remaining work, in order

1. Preserve the baseline decisions and run the short local pattern summary. No GPU or ASR rerun is needed.
2. Use error contexts and original sources to select a small number of clinically relevant ASR errors
   (negation, numbers, medications, conditions); distinguish lexical differences from changed meaning.
   Automatic token patterns alone are insufficient to score this task.
3. Consolidate the SOAP support/citation/omission findings already obtained. Freeze the evaluation rubric
   before broader comparisons; AI draft judgments are not independent clinical ground truth.
4. Complete the seven remaining development reference/ASR SOAP pairs under a fixed configuration
   when the evaluation protocol and review capacity justify that batch. Do not claim this is already done.
5. Implement reviewed-source SOAP-to-FHIR export with audit linkage; validate actual generated resources
   separately. The synthetic fixture PASS does not validate that future exporter.
6. Verify literature-reading progress and prepare the November supervisor update manually. Literature completion
   has not been established here, so no percentage for the whole month is asserted.

Before the trip, prioritise preservation and the bounded analysis above. No training or GPU session needs
to remain active. The exact scope of a web application and its integration work should be agreed separately.
