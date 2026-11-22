# Synthetic FHIR document V2 — personal development notes

Date: 2026-11-22. This is a fixture correction, not a clinical export.

The first official validation used HL7 Validator 7.0.6 (Git 86bf796ddc97), Java 17.0.12,
and hl7.fhir.r4.core#4.0.1. The uploaded V1 input hash matches the recorded hash.
Its OperationOutcome contains three errors, three warnings and one information item.

## Findings and correction

- Three errors reject example.org in identifier.system for Bundle, Patient and Practitioner.
  V2 uses three distinct stable urn:uuid namespaces for these synthetic fixture identifiers.
  They do not claim a real institution's identifier namespace.
- Three dom-6 warnings request resource-level narratives for Composition, Patient and Practitioner.
  V2 supplies generated XHTML narratives. Composition narrative includes the synthetic subject,
  author, draft status, date and all five section texts; Patient and Practitioner narratives
  explicitly identify fictional records.
- One information item describes Practitioner profile matching; it is not an additional error.

V2 has a new Bundle id and document identifier value. The original V1 example and validation
results must remain available. Composition and referenced resource identities are retained,
and the five section texts and reference links are unchanged.

The console terminal warning is separate from the resource findings. The next command sets
Java file encoding to UTF-8 to address the encoding warning. A terminal warning can still appear.

## Check status

Prepared and checked here: valid JSON, project skeleton checker PASS, all three resource narratives
parse as XHTML, no example.org namespace remains, original SOAP section texts and resource references preserved.
Official validation of V2 is still pending. Do not record a successful official validation until its
OperationOutcome and console output have been checked.

Keep the existing validator JAR for reproducibility. Recorded SHA256:
2686590539F0B3BA7683149B25D78249F6886C04E2C326E884C5049D8947DF89.
This hash identifies the JAR used in V1; it is not an independently verified publisher signature.

Primary references consulted:
- https://hl7.org/fhir/R4/datatypes-definitions.html#Identifier.system
- https://hl7.org/fhir/R4/narrative.html

The 12-case ASR metrics remain provisional. The user rechecked the initially flagged Day1 doctor
window and reported it aligned; all four sampled windows are now reported aligned. This limited
listening check does not verify every timestamp. No ASR correction or rerun is indicated by it.
