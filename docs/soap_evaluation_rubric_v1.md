# SOAP evaluation rubric v1

Date: 17 October 2026  
Last updated: 23 October 2026
Project: Clinical speech to structured medical records  
Status: Pilot working protocol; researcher verification pending

## Purpose and scope

This rubric defines a consistent method for reviewing evidence-linked SOAP notes generated from PriMock57 consultation transcripts during the pilot phase.

Each generated note is assessed against the transcript supplied to the model for that condition: the reference transcript or the ASR transcript. The review checks factual support, citation accuracy, SOAP section placement, preservation of uncertainty, treatment status, and repetition. Important omissions are recorded separately.

For the ASR condition, comparison with the reference transcript provides an additional check for transcription errors carried into the generated note. These are distinguished from errors introduced during note generation.

The current pilot review is a draft. Item-level judgments remain subject to researcher verification against the source transcripts. This rubric supports methodological development and does not constitute an independent clinical assessment or a validated measure of clinical safety.

The rubric may be revised following pilot verification and literature review. Any changes must be versioned and documented before use in subsequent experiments.

## Review unit and source

- One generated JSON item is one review unit. Keep its original section and position, for example subjective_1 or plan_3.
- Judge input support against the full transcript in that condition's request.json.
- Judge citation support against only the cited units. Include adjacent turns only when their IDs are also cited; otherwise record that context as missing from the citation.
- Use the reference transcript separately to investigate ASR differences. Do not silently substitute it for the ASR condition's input.
- Preserve the original generated files. Record judgments and corrections in a separate review table.
- A question alone does not establish a finding or denial. Read question-and-answer exchanges together when determining what the full input establishes.

## Two separate judgments per item

| Judgment | Yes | Partial | No | Uncertain |
|---|---|---|---|---|
| Input support | All factual details are supported by the full input, including polarity, attribution, timing and certainty. | Some details are supported, but another detail is unsupported, contradicted, overgeneralised or changes certainty/status. | No asserted factual content is supported, or the sole assertion is contradicted. | The source is too unclear to decide. |
| Citation support | The cited units support all factual details, with enough context to interpret them. | They support only part of the item, or essential context is not cited. | They do not support the item's factual content. | The cited wording is too unclear to decide. |

Partial is not a severity category. Explain precisely which details are supported and which are not. Preserve uncertainty rather than forcing a yes/no decision. An existing evidence ID passes an identifier check, but does not establish citation support.

## Additional checks

| Check | Rule |
|---|---|
| Subjective | Patient-reported symptoms, history, medication, allergies and social/family history. |
| Objective | Measurements or examination findings explicitly obtained or observed; reported symptoms do not become observed findings. |
| Assessment | Clinician-stated impressions or diagnoses; preserve tentative wording. |
| Plan | Clinician-stated advice, actions, treatments and follow-up; preserve offered, planned and completed status. |
| Review flags | Explain clinically relevant unclear wording, contradictions or ambiguous medication names, rather than repeating ordinary history. |
| Source uncertainty | Inspect source_uncertain alongside the text. Flag omitted ambiguity, conflicting source statements or uncertainty annotations. Ordinary tentative diagnosis language must also be retained in the text. |
| Repetition | Mark a later item that repeats an earlier item without adding relevant information; identify the earlier item. |

## Error categories

Allow multiple categories per item:

1. Unsupported or contradicted statement.
2. Wrong or incomplete citation.
3. Wrong SOAP section or review-flag purpose.
4. Lost uncertainty or changed treatment status.
5. Repetition.

Explain overgeneralisation, added conditions, omitted attribution or other specific issues in the notes. Keep ASR propagation as a separate annotation, because it describes error origin rather than a SOAP error category.

## Examples from the initial pilot discussion

These are illustrative judgments from the supplied discussion, not newly verified source-file findings.

| Example | Input support | Citation support | Explanation |
|---|---|---|---|
| Note states dermatitis definitely; full input says the clinician wonders whether the patient may have it; cited turn says only Yep. | Partial | No | Diagnosis has a basis, but certainty is overstated and citation does not support it. |
| Note combines reported redness with fever; full input supports redness and denies fever; citations establish neither. | Partial | No | The item mixes supported and contradicted details. Add wrong SOAP section if presented as an objective finding without examination evidence. |
| Note says return if not improving; input also specifies next week and cited unit supports the stated condition. | Yes | Yes | The statement is supported, but follow-up timing is incomplete. Record next week in the separate omissions check. |

## Omissions

Review missing information separately from errors in generated items.

For each target fact, first record whether it is recoverable in that condition's input: Yes / Partial / No / Uncertain. Then record note capture: Present / Partial / Missing.

- Present: accurately captured, including the relevant details being checked.
- Partial: included incompletely or inaccurately; specify the missing or altered detail.
- Missing: absent from the generated note.

If a fact is not recoverable in the ASR input, its absence cannot automatically be attributed to note generation. Record the source limitation separately.

Initial targeted list:

- Medication-history conflict and unclear medication name.
- Possible lactose intolerance.
- Reported tiredness.
- Coconut butter did not help.
- Return next week if not improving.

This list arose from one pilot case. It is not an exhaustive completeness standard and must not be treated as a general benchmark checklist for all cases.

## Investigating ASR effects

First assess each note against its own input. Then compare the relevant ASR wording with the reference wording and record:

- ASR difference carried into note: identifiable source difference retained in output.
- Generation issue: output adds, changes or misattributes information relative to its own input.
- Mixed or uncertain origin: both may contribute, or alignment is unclear.

Do not infer a causal ASR effect merely because the two notes differ. Generation can also vary between inputs, even with matching model/settings.

## Review record and reporting

Record the version, condition, item ID, generated statement, generated evidence IDs, draft support labels, error categories, explanation, researcher decision and verified transcript IDs.

Researcher decisions are Pending, Agree, Disagree and Uncertain. These describe verification status and are separate from the statement-level support labels.

### Researcher decisions and final fields

- **Pending:** The row has not been checked.
- **Agree:** The researcher has checked and accepts the complete draft judgment. Blank final fields inherit the corresponding draft values. No additional explanation is required when the existing explanation fully matches the researcher's judgment.
- **Disagree:** At least one part of the draft judgment changes. Enter the complete revised final support, citation and error-category values, and explain the changes.
- **Uncertain:** The researcher cannot resolve the judgment confidently. Explain the unresolved issue and record the available evidence.

Blank draft labels cannot be inherited. Enter the missing final judgments after reviewing the source.

Record the transcript IDs personally checked for every reviewed row. Preserve the draft judgments when making corrections so that changes remain traceable.

### Distinguishing No from Uncertain

Use **No** when the input does not establish the claim or contradicts it. A clinician question without a supporting answer does not establish a fact or denial.

Use **Uncertain** when ambiguous wording, unclear speaker attribution or an unclear answer prevents a confident judgment.

Uncertainty expressed appropriately in a generated statement does not automatically require an Uncertain support label. Assess whether the input supports the statement as written.

For statements containing several claims, use **Partial** when some claims are supported and others are unsupported, contradicted or unresolved. Explain the affected details.

### Omission records

Record input recoverability separately from note capture.

Recoverability is assessed against the transcript supplied to that condition. Corresponding V2 and V3 runs with identical inputs should receive the same recoverability judgment for the same information target. Any revision to that judgment should be applied consistently.

Capture is assessed across the generated note. Information appearing in the transcript does not establish that it was captured in the note.

Possible lactose intolerance may be recoverable as an uncertain history even when a confirmed diagnosis is not recoverable. Likewise, medication ambiguity may be identifiable even when the medication name cannot be resolved.

For omission rows, blank final fields inherit the draft values only when the researcher agrees and those draft values are populated.

### Before reporting results

1. Confirm the item inventory against each saved candidate.
2. Check the review judgments against the corresponding input transcripts and record researcher decisions.
3. Resolve inconsistent labels for equivalent statements or explain why their contexts justify different judgments.
4. Count input support and citation support separately using each run's reviewed item total as its denominator.
5. Report Uncertain labels explicitly. Error categories overlap, so category totals may exceed the number of items.
6. Report targeted omissions separately, including the checklist scope and input recoverability.
7. Keep technical validation separate from content review.
8. Describe differences in model, prompt, schema, generation settings, inputs and runtime versions.
9. Do not derive a single overall clinical accuracy score from these exploratory pilot judgments.

If unresolved judgments remain, label the results provisional and identify the affected items.

## Applying this version

Save this working protocol in the project as docs/soap_evaluation_rubric_v1.md. Commit it separately from generated outputs. Record any subsequent rule changes as a new version or explicit revision, and recheck affected earlier judgments for consistency.

Next experiment decision: use the verified review to select one targeted improvement. Document the hypothesis and change before running it. Use the same model, prompt, schema and generation settings for both conditions, with each condition receiving its corresponding reference or ASR transcript. Preserve the V2 baseline outputs for comparison. Further pilot revisions may be needed before freezing the benchmark design.

Source: the project conversation supplied in this chat, including the paired V2 review, review corrections and omissions discussion. No original experiment files were re-opened to produce this protocol.


## Change history

### 23 October 2026
Clarified inheritance of draft values for Agree rows, requirements for revised judgments, and the distinction between No and Uncertain. Added rules for consistent omission recoverability across identical inputs and separate reporting of recoverability and note capture.