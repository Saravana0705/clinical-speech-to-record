# November checkpoint — personal research notes

These are working notes for planning and discussion. Write submitted reports yourself from your research records.

## Verified progress

- All 12 development cases have ASR transcripts and word timestamps with the pinned small.en CPU int8 configuration.
- All 12 have provisional clear-interval WER/CER scores. The five original pilot cases reproduce the previous results.
- Pooled WER: 1,297 / 9,893 reference words = 13.11%; pooled CER: 3,421 / 38,874 characters = 8.80%.
- Annotated speaker-time excluded by the scoring policy: 40.46%. This is not a fraction of total recording wall time.
- Doctor pooled WER: 9.14%; patient pooled WER: 19.44%. These descriptive results do not establish the reason for the difference.
- Word errors: 356 substitutions, 875 deletions and 66 insertions. Deletions dominate; diagnosis requires source/timing checks.
- Reserved evaluation cases have not been used for development in this workflow.
- The five pilot consultations have paired reference/ASR 14B V3 SOAP outputs. This does not mean all 12 have SOAP outputs.
- Model-size, prompt and grounding experiments are retained with technical validation and logs.
- Qwen2.5 14B V3 remains a provisional research baseline. V6 and the second-pass grounding revision have not shown
  consistent improvements sufficient to adopt them as defaults on the checked cases.
- The initial FHIR mapping design and synthetic example are supplied separately. Official FHIR validation remains open.

Technical PASS indicates schema/provenance checks, not factual correctness or clinical usability.
Do not describe WER as 86.89% clinical accuracy or infer medication/allergy accuracy from aggregate WER.

## Bounded work before the trip

1. Run the FHIR synthetic example checks and retain the mapping design in Git.
2. Package two ASR cases for an exclusion/timestamp audit: day1_consultation07 (71.54% excluded annotated speaker-time)
   and day5_consultation08 (17.34%). The selection tests different exclusion burdens; it is not a representative sample.
3. Inspect the returned source/timing evidence before changing the ASR configuration or interpreting the pooled score as final.
   Text and timestamp checks cannot settle auditory ambiguity; selected audio checks may still be needed.
4. Check the remaining November commitments against your own plan and literature notes. Literature review completion has
   not been verified in this session; avoid inventing a percentage for the whole month.
5. Preserve result ZIPs, executed notebooks, configuration hashes and current Git state in a durable local backup.

Do not spend the remaining time on another model/prompt sweep. Further tuning should follow a small error taxonomy
separating transcription, source ambiguity, unsupported SOAP claims, omissions, attribution and citation errors.

## Resume after the trip

Resolve issues found by the bounded audit, record the chosen baseline and limitations, run official R4 validation on the
synthetic example, then implement reviewed-source export and broader validation under the agreed protocol.
No work or GPU session needs to be left running during the trip.
