# ASR critical-span trace — personal research notes

Date: 2026-11-22. Scope: three examples selected after observing development ASR errors.
These notes compare supplied transcripts and retained SOAP outputs. No target audio was supplied or listened to here.
The earlier four-window timing spot-check is separate and does not confirm these target words.

## Source checks

The new Day3 consultation04 reference and ASR metadata hashes match the inputs recorded in the
12-case development scoring report. Its doctor interval 145.499461–147.527027 seconds is untagged
and reads: OK, no sputum, OK. The nearby ASR segment reads: Okay, that's beautiful.
The preceding patient reference interval contains an unintelligibility tag; do not silently promote
that patient's wording into a verified clear statement. The clear doctor interval itself is scorable.

The accompanying JSON retains exact interval identifiers, source hashes, reference text and ASR word
text selected by reference-interval midpoint. These are research regression examples, not clinical facts.

| Case | Span | Finding | Downstream status |
| --- | --- | --- | --- |
| day1_consultation07, patient | 506.16–516.88 seconds | Local diabetes statement is truncated in ASR | No SOAP output for this case is available in the checked archives; no downstream omission is established |
| day5_consultation08, patient | 247.72–253.71 seconds | salbutamol is rendered as subatomic | Existing 14B V3 ASR SOAP review flag identifies subatomic as an unclear medication name |
| day3_consultation04, doctor | 145.50–147.53 seconds | no sputum is rendered as that's beautiful | No SOAP output for this case is available in the checked archives; downstream effect is unknown |

Day1 diabetes still appears in an earlier doctor's ASR question. Therefore the observed local deletion
does not prove that all diabetes information is absent from the whole ASR transcript. Attribution and
certainty still require context; a doctor's question is not itself a patient-confirmed diagnosis.

Day5 ASR SOAP has the flag Medication name 'subatomic' is unclear, citing day5_consultation08_asr_turn_0062.
It uses a generic inhaler statement elsewhere. This demonstrates an uncertainty flag for this example;
it does not establish the accuracy of the full note, its dosing statements, medication use or citations.
The paired reference SOAP mentions salbutamol, but its regular-use statement and cited support were
already problematic in the earlier review. Do not treat the reference-generated SOAP as ground truth.

## Decisions

- Keep the 13.11% WER baseline and all saved inputs unchanged.
- Do not automatically replace subatomic with a medication name or infer a negated finding from a topic question.
- Preserve these three diagnostic examples for future ASR comparisons, alongside broader WER/CER and coverage.
- A model passing these selected examples alone would not establish generalisation, safety or clinical readiness.
- Improving transcription of names and negation is a more direct hypothesis to test for these examples
  than another SOAP prompt variant. No stronger ASR model has been run or selected by this audit.

## Immediate remaining check

Listen to data/raw/primock57/audio/day3_consultation04_doctor.wav at 02:23–02:30 and report whether
the spoken phrase is no sputum, something else, or unclear. The target reference interval is about
02:25.50–02:27.53. This is a lexical check, distinct from the earlier timestamp spot-check.
If the target is unclear or differs from the reference, keep the original files and label the case
as a reference/audio ambiguity rather than declaring an ASR error based on text alone.

After this, design a bounded stronger-ASR comparison using a frozen baseline, fixed decoding and an
explicit GPU control if runtime/precision changes. Preserve development/reserved separation. Do not
introduce a larger model as the default before measuring both error changes and runtime.
