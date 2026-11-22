# Development SOAP batch: mixed technical outcome — personal research notes

Date: 2026-11-22. The user downloaded the intermediate ZIP and executed notebook, then stopped Kaggle.
The checkpoint contains all fourteen generation attempts. The final validation correctly refused to
create an archive labelled COMPLETE. No original result should be overwritten or retrospectively relabelled.

## Offline findings

ZIP integrity passes. All fourteen raw responses, raw texts, candidates, requests, metadata and
before/after GPU records are present. The recheck uses the fixed V3 request/schema/options, exact
prepared-input hashes, runtime/model locks, raw-response parsing, citation IDs and saved status flags.
It reproduces thirteen technical passes and one technical failure. No model call or repair is performed.

| Scope | Generated | Technical passes | Technical failures |
| --- | ---: | ---: | ---: |
| New seven non-pilot development cases, reference/ASR | 14 | 13 | 1 |
| Five pilot pairs retained from earlier checked batches | 10 | 10 | 0 |
| Combined development baseline inventory | 24 | 23 | 1 |

The last row is an inventory including the ten previously checked pilot outputs; the new auditor
rechecks only the fourteen new attempts. All twelve development cases now have reference/ASR output
attempts. Do not say all twenty-four passed validation or have been semantically reviewed.

## Failed item

Run: day5_consultation06 / ASR, qwen14b_v3_devcomplete_v1.
Location: subjective[2], the THIRD Subjective item (zero-based index 2).
Generated text: Patient reports vomiting and high fever.
Generated evidence IDs:
- day5_consultation06_asr_turn_0027 — exists.
- day5_consultation0013 — does not exist in the input.

The first cited turn is a patient statement about throwing up and difficulty keeping fluids down.
A separate patient statement about a serious temperature appears at day5_consultation06_asr_turn_0023.
This establishes that relevant fever text exists elsewhere in the input. It does not make the generated
identifier valid or establish a mechanically correct replacement. No measured temperature is supplied by this audit.

Keep the original candidate, invalid ID, failure metadata and raw response. Do not replace the bad
identifier, remove it and declare a pass, drop the failed case from the denominator, or rerun until
a convenient passing output appears. A separate future revision can be evaluated as a different condition.

## What this means

The model finished the response normally; this is not a download failure, CPU fallback or output-length stop.
The technical validator caught an invalid source ID. Thirteen passes establish the checked structural and
provenance properties only; valid IDs do not establish correct support, speaker attribution, uncertainty or completeness.
No blanket prompt/model improvement follows from this one failure.

The current fixed baseline is preserved. The next phase should evaluate support and omissions in the
reference/ASR pairs, prioritising negation, medications, doses, uncertainty and conditional plans.
Any AI-generated draft judgments require human adjudication before being described as reference labels.
Keep automatic technical failure rates separate from content-support and omission scores.

## Next local step

Run the supplied offline auditor and retain its machine-readable status table. The expected audit status
is AUDITED_MIXED_RESULTS, not a fourteen-run technical PASS. The command succeeds when it has
successfully audited all attempts; individual note failures are recorded inside the audit.
No Kaggle session or rerun is required. The failed output remains available for error analysis.
After preserving this checkpoint, semantic evaluation can continue without GPU inference.
