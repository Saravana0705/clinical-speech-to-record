# SOAP pilot review summary

Date: 23 October 2026  
Consultation: day1_consultation08  
Status: Researcher review recorded; final consistency checks completed.

## Scope and run configuration

This pilot examined SOAP notes generated from the reference and ASR transcripts of one PriMock57 consultation. Two prompt versions, V2 and V3, were tested, producing four notes.

V3 appended explicit question-and-answer grounding instructions to the V2 prompt. The intended change was to reduce assertions inferred from clinician questions without a clear supporting answer.

The corresponding transcript inputs, model digest, schema and generation settings were unchanged. However, V2 used Ollama 0.40.3 and V3 used Ollama 0.40.4. Therefore, observed differences cannot be attributed solely to the prompt revision.

All four runs passed the recorded technical validation checks. Technical completion was assessed separately from note content.

## Review procedure

The review covered 74 generated items and 24 targeted omission checks.

Each generated statement was assessed against the transcript supplied to its own condition. Input support and citation support were judged separately using Yes, Partial, No and Uncertain.

The statement review also considered SOAP section placement, preservation of uncertainty, treatment status, repetition and unsupported causal interpretations. Omissions were assessed across the whole note using six selected information targets per run.

The workbook contains draft judgments and recorded researcher decisions. For Agree rows, blank final fields inherit the draft values. Revised judgments are recorded in the final fields.

## Statement support and citation results

The following counts reflect the review workbook before resolution of the remaining consistency checks. Items include review flags as well as SOAP statements.

### Input support

| Run | Total items | Yes | Partial | No | Uncertain |
|---|---:|---:|---:|---:|---:|
| V2 Reference | 17 | 4 | 10 | 0 | 3 |
| V2 ASR | 21 | 6 | 10 | 3 | 2 |
| V3 Reference | 24 | 17 | 1 | 1 | 5 |
| V3 ASR | 12 | 4 | 6 | 1 | 1 |

### Citation support

| Run | Total items | Yes | Partial | No | Uncertain |
|---|---:|---:|---:|---:|---:|
| V2 Reference | 17 | 1 | 9 | 7 | 0 |
| V2 ASR | 21 | 4 | 9 | 8 | 0 |
| V3 Reference | 24 | 6 | 9 | 9 | 0 |
| V3 ASR | 12 | 0 | 9 | 3 | 0 |

These counts describe generated items within each run. They do not establish overall clinical accuracy or demonstrate that one prompt version performs better. Output lengths and statement composition differ across runs.

## Targeted omissions

The six information targets were:

1. Medication-history conflict or unclear medication name.
2. Possible lactose intolerance.
3. Reported tiredness.
4. Coconut butter providing no benefit.
5. Returning next week if symptoms do not improve.
6. Family history of asthma and hay fever.

Recoverability describes whether the target information is available from the condition's input transcript. Capture describes whether the generated note represents that information accurately.

| Run | Targets checked | Present | Partial | Missing | Uncertain |
|---|---:|---:|---:|---:|---:|
| V2 Reference | 6 | 0 | 2 | 4 | 0 |
| V2 ASR | 6 | 0 | 3 | 3 | 0 |
| V3 Reference | 6 | 0 | 4 | 2 | 0 |
| V3 ASR | 6 | 0 | 1 | 5 | 0 |

These are counts for a selected checklist, not an exhaustive measure of all clinically relevant omissions. Some targets are only partly recoverable from the input.

## Main findings

Unsupported denials and citation errors persisted after the V3 prompt revision. Examples included allergy-related statements inferred from clinician questions and citations that omitted the answer or supporting context.

Patient-reported symptoms and history were also placed in Objective. These section-placement errors were assessed separately from factual support.

Uncertainty and conflicting medication information were not consistently represented. Follow-up advice was included, but the timing of “next week” was omitted across the four notes.

The V3 ASR note contained fewer items than the V2 ASR note. Reduced length did not establish improvement because unsupported assertions and important omissions remained.

## Limitations

Only one consultation was examined, and it was also used for prompt development. The findings are exploratory and cannot be generalised to the full dataset.

The review used researcher verification of draft judgments. It does not provide an independent second-rater assessment, inter-rater agreement or a clinical safety evaluation.

The selected omission checklist is not exhaustive. Generated items may contain several claims, and error categories may overlap.

The Ollama version changed between V2 and V3. A matched-runtime comparison would be required to isolate the effect of the prompt revision more closely.

## Decision and next work

Preserve all saved outputs and metadata. Do not claim an overall improvement or a prompt-only effect from this experiment.

Complete the remaining review consistency checks, update the summary counts if necessary and save a dated review record. Document the clarified decision rules in the evaluation rubric.

No further inference is required to consolidate this pilot. The next work is to complete the literature synthesis, prepare the October supervisor report and define the subsequent evaluation plan.