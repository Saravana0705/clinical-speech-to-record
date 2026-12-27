# Speechmatics Oak 1 - Synthetic Feasibility V1

Date: 2026-12-27

## Configuration

- Provider: Speechmatics
- Requested model: oak-1
- Region: EU1
- Account: Free
- Language: multi
- Language hint: en
- Processing mode: asynchronous batch
- Model training: disabled in workspace settings
- Reference-derived prompting: disabled
- Dataset audio submitted: no
- Reserved evaluation cases used: no

## Results

| Metric | 2 minutes | 15 minutes |
| --- | ---: | ---: |
| Reference words | 240 | 1881 |
| Substitutions | 7 | 55 |
| Deletions | 9 | 59 |
| Insertions | 0 | 0 |
| Diagnostic WER (%) | 6.6667 | 6.0606 |
| Diagnostic CER (%) | 5.9097 | 5.3808 |
| Observed job completion seconds | 7.5 | 35.078 |
| Real-time factor | 0.0625 | 0.038976 |
| Native words | 229 | 1810 |
| Timestamp anomalies | 0 | 0 |

Pooled reference words: 2121.
Total word errors: 130.
Pooled diagnostic WER: 6.1292%.

## Error investigation

All observed alignment error patterns concerned numerical
or measurement-unit formatting differences.

- Blood pressure formatting: 84 word error operations.
- Medication quantity formatting: 36 word error operations.
- Spoken number to digit conversion: 10 word error operations.

The original diagnostic metrics are retained.

## Evidence and data handling

- Native responses preserved locally.
- Original evidence files verified: 21.
- Both remote deletion requests returned HTTP 200.
- Local evidence remained unchanged following deletion.
- Backend model version was unavailable.
- Absolute zero retention was not independently verified.

## Credit consumption

- Initial grant: 100 credits.
- Consumed: 0.085 credits.
- Displayed remaining credits: 99.92.
- Observed rate: 0.30 credits per audio hour.
- Estimated development consumption: 1.0225 credits,
  before conservative rounding.

## Assessment

Synthetic technical feasibility: PASS.

The repetitive synthetic recordings are not sufficient
to establish conversational medical ASR superiority.

## References

https://docs.speechmatics.com/speech-to-text/models

https://docs.speechmatics.com/administration/regions

https://docs.speechmatics.com/administration/security-and-compliance

https://docs.speechmatics.com/api-ref/batch/delete-a-job
