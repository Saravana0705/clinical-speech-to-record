# ASR API Data-Handling Eligibility Assessment - Version 1

Date: 2026-12-17

Status: Preliminary assessment completed.
Final dataset-processing eligibility remains pending.

Purpose: Internal technical research notes.

## 1. Objective

Assess commercial ASR providers before submitting
PriMock57 recordings for development benchmarking.

## 2. Dataset considerations

- PriMock57 contains simulated clinical consultations.
- The recordings contain real human voices.
- The dataset is licensed under CC BY 4.0.
- Copyright permission does not automatically establish
  all data-processing permissions.
- Institutional clarification has been requested.
- No PriMock57 recordings have been submitted to the
  commercial ASR APIs during connectivity testing.

## 3. Evidence preservation

Provider documentation, contractual documents and
account screenshots are stored locally under:

docs/provider_evidence/

The directory is excluded from Git.

Evidence inventory:

docs/asr_api_provider_evidence_manifest_v1.csv

Eleven evidence files were inventoried on 2026-12-17.
All eleven files passed SHA256 verification.

## 4. Deepgram Nova-3 Medical

Verified:

- Synthetic connectivity test passed.
- EU API endpoint used successfully.
- Word-level timestamps available.
- Medical model identity returned.
- Model Improvement Program opt-out verified.
- Promotional credits available.

Pending:

- DPA applicability to the current account.
- Audio and transcript retention conditions.
- Scope of European processing and storage.
- Any additional contractual requirements.

Provider representatives directed the researcher
to the Deepgram GitHub community for questions.

Decision: Retain for technical testing.
PriMock57 processing remains on hold.

## 5. Microsoft Azure MAI-Transcribe-2.5

Verified:

- Synthetic connectivity test passed.
- North Europe regional endpoint used.
- Verbatim transcription requested.
- Word-level timestamps available.
- Microsoft Customer Agreement account type identified.
- Microsoft DPA downloaded and preserved.
- Free trial credits available.

Pending:

- Contractual applicability to the research use case.
- Service-specific retention and training conditions.
- Processing location guarantees for the selected model.
- Independent confirmation of executed model identity.
- Full-length audio compatibility.

Decision: Retain for technical testing.
PriMock57 processing remains on hold.

## 6. Google Cloud Chirp 3

Verified:

- Synthetic connectivity test passed.
- Speech-to-Text V2 API used.
- EU regional endpoint used.
- Word-level timestamps available.
- Optional data logging disabled.
- DPA and relevant service documentation preserved.
- Free trial credits available.

Pending:

- Contractual applicability to the research use case.
- V2 Chirp 3 specific retention and training conditions.
- Regional processing commitments for the selected model.
- Batch transcription and temporary storage requirements.
- Full-length audio compatibility.

Speech-to-Text V1 data-handling documentation must not
automatically be treated as confirmation of V2 behavior.

Decision: Retain for technical testing.
PriMock57 processing remains on hold.

## 7. Other providers

AssemblyAI:

Conditional candidate due to free-account data retention
and model-improvement considerations.

ElevenLabs:

Conditional candidate due to regional processing,
contractual and financial considerations.

Soniox:

Deferred because additional funding is required.

## 8. Institutional clarification

The thesis supervisor has been contacted regarding
commercial API processing of the research dataset.

A response is pending.

Supervisor silence is not treated as formal approval.

## 9. Current execution decision

Continue:

- Synthetic audio testing.
- Full-length API compatibility assessment.
- API benchmark implementation.
- Common-format transcript conversion.
- Evaluation pipeline validation.

On hold:

- Submission of PriMock57 recordings to commercial APIs.
- Commercial API development benchmark execution.
- Final ASR model selection.

The 45 reserved evaluation cases remain untouched.

## 10. Limitations

Evidence collection and hash verification do not
establish legal or contractual compliance.

European endpoints do not independently establish
all processing and storage location guarantees.

This assessment is preliminary and must be updated
when additional authoritative evidence is available.
