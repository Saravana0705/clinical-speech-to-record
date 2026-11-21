# Initial FHIR R4 mapping — research design notes

Date: 2026-11-21. Target: FHIR R4, core version 4.0.1.
Purpose: initial November mapping and validation design, with a synthetic example.
This file is a working design note, not text for submission in a thesis progress report.

## Scope and rationale

Begin with a narrative document to preserve the reviewed SOAP wording and uncertainty.
A document Bundle has a Composition first, with the referenced subject and author included.
This gives a small implementation target without generating coded diagnoses or orders from uncertain model output.
The included example is fictional; no PriMock57 consultation has been converted to FHIR by this package.

## Mapping proposal

| Research input | Initial representation | Rule |
| --- | --- | --- |
| Reviewed SOAP Subjective items | Composition.section titled Subjective, with XHTML narrative | Preserve wording, negation and uncertainty; one list item per statement in a future exporter |
| Reviewed Objective items | Objective section narrative | Do not move reported symptoms into measured findings |
| Reviewed Assessment items | Assessment section narrative | Preserve provisional/possible language |
| Reviewed Plan items | Plan section narrative | Preserve conditional plans; do not create executable orders |
| ReviewFlags | Research review notes section | Preserve concerns; unresolved important concerns block any clinical release |
| De-identified case identifier | Patient.identifier in a project namespace | A case ID is not a verified real-world patient identity |
| Explicit supplied author metadata | Composition.author referencing an included resource | Never invent a treating clinician; example author is fictional |
| Document identity and assembly time | Bundle.identifier and Bundle.timestamp | Assign a new identifier for each actual document instance; example values are fixed test data |
| Evidence IDs, source hashes, model/prompt identity | Separate research audit sidecar | Evidence turn IDs are not FHIR resource references; keep statement-to-source links outside this initial document |

Composition status is preliminary under this project's draft policy. This status alone does not establish review or safety.
Composition.type uses human-readable text in the example. Selection of a document code and any local profile remains open.
No national implementation guide or receiving EHR is assumed; do not claim compliance with one.

For a future real draft, the audit sidecar should record source case/condition, input hashes, exact reviewed SOAP hash,
reviewer decision/time, unresolved issues, model digest, runtime/prompt version, generated document hash and validation results.
No clinical attester is inserted automatically. Patient/author/date metadata must be explicitly provided and verified.

## Later structured mapping — deferred

Observation may represent explicitly documented measurements; Condition may represent clinician-stated assessments with
appropriate status; AllergyIntolerance requires explicit allergy evidence. MedicationStatement describes actual medication use;
MedicationRequest represents an actual medication order, and ServiceRequest an actual service request.
These resources require a separate fact model, terminology decisions, subject linkage and review. They are not implemented here.
Narrative presence does not imply that these structured facts exist or that a FHIR document is clinically complete.

## Validation layers and acceptance evidence

1. Offline project checks: run the included checker and ten regression tests. It checks a fixed synthetic skeleton,
   section presence, internal references, draft status and a restricted XHTML subset. It does not implement the whole FHIR specification.
2. Official conformance validation: subsequently validate against core R4 4.0.1 with the HL7 validator.
   Record the validator release/hash, core package version, exact command, terminology configuration, date and complete output.
   Resolve errors, review and classify warnings, and preserve the validation output with the exact document hash.
   Add a receiving-system profile only once a target has been chosen. This layer has NOT been run for this package.
3. Source fidelity: compare every exported statement against the reviewed SOAP and cited transcript. Check negation,
   uncertainty, subject, speaker, medication details, omissions, section assignment and conditional plans.
4. Human release decision: accept research drafts separately from clinical release. Technical validation cannot verify clinical truth.

No export of actual model-generated clinical content is implemented in this package. An eventual exporter should require
an explicit review record tied to the exact SOAP hash; changed content invalidates the prior decision.

## What this closes and what remains

Prepared: initial R4 scope, mapping table, synthetic document and reproducible project-level checks.
Remaining: official validator execution, reviewed-source export, profile/terminology decisions, user testing and any EHR integration.
The initial November design task can be recorded as prepared; full FHIR implementation remains future work.

## Primary sources consulted 2026-11-21

- FHIR R4 Documents: https://hl7.org/fhir/R4/documents.html
- FHIR R4 Composition: https://hl7.org/fhir/R4/composition.html
- FHIR R4 Bundle: https://hl7.org/fhir/R4/bundle.html
- FHIR R4 Validation: https://hl7.org/fhir/R4/validation.html

The mapping choices and draft policy above are project design decisions. The local checks are not an HL7 certification or full conformance test.
