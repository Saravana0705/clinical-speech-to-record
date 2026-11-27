# November evidence index — personal checkpoint

Date: 27 November 2026. This is an index of evidence for the author, not submitted report prose. Repository paths below are relative to clinical-speech-to-record. Presence on the user's computer still needs the supplied local check; generated result folders may be Git-ignored and require independent backup.

| Evidence | Location / identifier | Scope |
| --- | --- | --- |
| Fixed split | configs/primock57_split_v1.json | 12 development; five pilot subset; 45 reserved |
| Baseline ASR | results/asr/small_en_cpu_int8_words_v2/ | 12 development cases |
| ASR scores | results/evaluation/asr_development_clear_intervals_spelling_v2/ | WER 1297/9893 = 13.11%; CER 3421/38874 = 8.80%; retained-interval policy |
| ASR error analysis | results/evaluation/asr_error_patterns_v1/ | S356, D875, I66; 411 deleted filler tokens within 875 deletions; not a clinical error rate |
| Critical spans | docs/asr_critical_error_trace_2026-11-22.md; configs/asr_critical_span_regression_v1.json | Selected examples; no sputum audio confirmation recorded |
| GPU comparison decision | docs/asr_gpu_comparison_decision_2026-11-22.md | Selected three cases; original CPU baseline retained |
| SOAP mixed batch | results/evaluation/soap_devcomplete_mixed_audit_v1/; docs/soap_development_mixed_batch_2026-11-22.md | 14 attempts: 13 technical passes, one preserved citation failure |
| Day3 review | docs/review_evidence/day3_focused_review_decisions_v1.json | Eight purposively selected items and four omission checks |
| Day4 direct review | docs/review_evidence/day4_full_note_review_decisions_v1.json | 29 researcher-labeled items; preserve original |
| Day4 AI reconciliation | docs/review_evidence/day4_full_note_review_decisions_v2.json | Nine AI-amended rows, four AI omission checks; other 20 retained |
| FHIR mapping | docs/fhir_r4_initial_mapping_v1.md | Initial research mapping |
| FHIR example | examples/fhir_r4/soap_document_synthetic_v2.json | Synthetic example, not generated clinical output |
| Successful FHIR validation | results/evaluation/fhir_r4_synthetic_v2_retry1/ | Validator exit 0, zero errors/warnings |

## Evidence outside Git to preserve

Keep original downloaded archives for the pilot GPU runs, recovery/devexpand, prompt/grounding experiments, ASR GPU comparison and the mixed SOAP batch. Successful FHIR logs, ASR scoring reports, prepared SOAP inputs, raw requests/responses and generated results must be backed up even if ignored by Git. The current source-only Git repository does not imply that these artifacts are stored in Git.

Useful archive names from this session include soap_gpu_results.zip, soap_gpu_results_recovery3_COMPLETE.zip, soap_devexpand_v3_results_COMPLETE.zip, soap_prompt_v6_results_COMPLETE.zip, soap_grounding_v1_results_COMPLETE.zip, asr_gpu_comparison_v1_COMPLETE.zip, soap_devcomplete_v3_results.zip, and fhir_r4_synthetic_validation_v2_retry1.zip. This list is a guide, not proof that every file remains in Downloads. Do not discard originals simply because a summary or notebook was saved.

## Current project decisions

- Retain the original CPU small.en baseline and the recorded 14B V3 SOAP baseline for the current comparison. Preserve alternative experiments rather than claiming a consistent improvement that was not established.
- Preserve day5_consultation06/asr invalid citation as a technical failure. Do not edit its generated citation or silently rerun until it passes.
- Report all-12-case generation/scoring separately from the limited semantic review. Technical passes are not content passes.
- Use the synthetic FHIR pass only for initial mapping/validation scope. Real-note export and deployed app work remain future tasks.

## Remaining November closeout

1. Commit the Day4 v1/v2 records and these checkpoint documents.
2. Confirm a repository backup plus a private results/input backup; original dataset/audio need their own retained source or backup.
3. User completes the promised three-paper reading and records titles/dates/takeaways in their own words. Reading is considered covered in scheduling, not falsely recorded as already finished.
4. User writes the November update independently, with limitations and explicit December carryover. Do not copy AI-generated notes as the submitted report.

The original November plan included an operational research workflow and an initial FHIR approach; it did not promise a deployed app or complete clinical validation. Close the month with truthful scope. Broader semantic review, final reserved-set evaluation design, real-note FHIR export and app work remain unfinished.
