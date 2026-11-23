# Day3 focused SOAP review — personal research notes

This is a research record for the author, not a submitted thesis report.

Case: day3_consultation04. Review completed 23 November 2026 (UTC).
The researcher returned 12 Agree decisions with checked transcript IDs: eight selected SOAP items and four omission checks. All four omission checks record that the complete corresponding note was inspected. The decisions file is preserved unchanged.

## Findings within the selected sample

| Label | Full-input support (8 items) | Citation support (8 items) |
| --- | ---: | ---: |
| Yes | 4 | 1 |
| Partial | 2 | 2 |
| No | 0 | 3 |
| Uncertain | 2 | 2 |

R7 (immediate escalation instruction) and R8 (no phlegm) retain uncertain support from the ASR input. Agreement with an Uncertain draft does not resolve the underlying uncertainty. R1 also retains uncertain citation support.

Both the reference-input note and ASR-input note omit two selected, recoverable details: lack of relief from the blue inhaler, and possible future antibiotics/additional steroids depending on assessment findings. These are two targets checked in two conditions (four checks), not four distinct clinical facts.

The sample illustrates that an item can be supported elsewhere in the input while its cited units fail to support it. Existing citation IDs and valid JSON alone do not establish semantic support.

## Verification and limits

The receipt checks unique row IDs, consistency with the issued packet, final-field inheritance, checked transcript IDs, omission acknowledgements and the original input/candidate hashes. These checks validate the review record; they do not independently validate the researcher's clinical judgments or prove what was read.

The packet was purposively selected, unblinded and AI-assisted, with draft labels visible to the researcher. All 12 drafts were accepted. This is researcher verification of a targeted example, not independent clinical assessment or an inter-rater agreement study. Do not report its counts as accuracy, omission rates or representative performance for the full case or development set. Uncertain labels remain explicit.

No model calls, original candidate edits, citation repairs or changes to technical pass/fail status occurred. The development inventory remains 24 generated baseline attempts, 23 technical passes and one preserved citation failure. This focused review covers a subset of two notes only.

## Next work

1. Preserve the decisions and receipt with these notes in Git.
2. Define and record the next review scope before inspecting further outputs. Review complete notes with a fixed rubric, rather than selecting only conspicuous errors. Hide draft judgments in the next packet to reduce anchoring.
3. Continue semantic review across development cases, keeping input support, citation support, omissions and technical failures separate. Do not rerun or silently repair the preserved failure.
4. Consolidate the Month-2 checkpoint in the author's own words after reviewing the evidence. Broader review remains unfinished; this packet does not establish a completion percentage.
