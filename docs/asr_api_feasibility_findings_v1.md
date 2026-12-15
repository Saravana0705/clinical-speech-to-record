# ASR API Feasibility Findings - Version 1

**Date:** 15 December 2026

**Status:** Initial technical feasibility assessment completed.

## 1. Objective

Investigate commercially available ASR systems for clinical conversation transcription and assess their suitability for the comparative development benchmark.

The assessment considers:

- API accessibility and authentication.
- Clinical transcription capabilities.
- Word-level timestamp availability.
- Regional processing options.
- Financial feasibility.
- Reproducibility and model identification.
- Data retention and model-training policies.

## 2. Test methodology

The same synthetic clinical audio was submitted to each tested API.

- Audio file: synthetic_clinical_v1.wav
- Duration: 17.2918 seconds
- Language: English
- Expected word count: 36
- Content: Symptoms, medical history, medication, negation and follow-up information.
- No PriMock57 recordings were submitted during connectivity testing.

The test assessed API connectivity, transcription availability, word-level timestamps and basic transcript consistency.

## 3. Candidate findings

### 3.1 Deepgram Nova-3 Medical

- Synthetic connectivity test passed.
- EU endpoint successfully used.
- Medical model identification returned by the provider.
- Word-level timestamp validation passed.
- Model Improvement Program opt-out requested and verified in the dashboard.
- Available account credits: USD 200 before test usage.

Decision: Retain for further feasibility assessment and development benchmarking, subject to data-handling review.

### 3.2 AssemblyAI Universal-3 Pro Medical

- Synthetic connectivity test passed.
- Medical domain configuration accepted.
- Word-level timestamp validation passed.
- Minor number-formatting difference observed.
- Available promotional credits: USD 50.
- Free account data retention and model-improvement policies require further consideration.

Decision: Conditional candidate pending data-handling suitability.

### 3.3 ElevenLabs Scribe v2 Medical

- Synthetic connectivity test passed.
- Word-level timestamp validation passed.
- Requested medical model configuration accepted.
- Executed model version was not independently identified in the response.
- Workspace model-improvement setting disabled.
- Free transcription allowance is insufficient for the complete development dataset.

Decision: Conditional candidate pending funding and data-handling assessment.

### 3.4 Google Chirp 3

- Google Cloud Speech-to-Text V2 API enabled.
- Application Default Credentials configured.
- EU regional endpoint successfully used.
- Synthetic connectivity test passed.
- Word-level timestamp validation passed.
- Minor number-formatting difference observed.
- Available trial credits: EUR 273.17 as displayed during verification.
- Trial expiry: 16 March 2027.

Decision: Retain for further feasibility assessment and development benchmarking.

### 3.5 Microsoft Azure MAI-Transcribe-2.5

- Azure Speech S0 resource configured in North Europe.
- Initial connection failed because the attempted custom endpoint could not be resolved.
- Corrected regional endpoint returned HTTP 200.
- Verbatim transcription and word-level timestamps requested.
- Synthetic connectivity test passed.
- Word-level timestamp validation passed.
- Normalized transcript matched the expected text.
- Requested model configuration accepted, but executed model identity and version were not independently confirmed.
- Available trial credits: USD 200 as displayed during verification.
- Trial validity remaining: approximately 30 days.

Decision: Retain for further feasibility assessment. Prioritize eligible experiments before trial credit expiry.

### 3.6 Soniox

- Provider support enabled EU region access.
- Educational or free evaluation credits were not offered.
- Minimum funding requirement of USD 10 identified.
- No payment made.
- Connectivity test not performed.

Decision: Defer until the feasibility and performance of other candidates have been assessed. Reconsider if additional benchmarking is justified.

## 4. Preliminary findings

Five commercial ASR configurations successfully completed synthetic connectivity testing and returned usable word-level timestamps.

The tests establish basic technical compatibility with the proposed timestamp-based evaluation pipeline.

Google Cloud and Azure trial credits improve the financial feasibility of evaluating additional commercial ASR systems without immediately consuming the thesis's personal API budget.

## 5. Limitations

- Only one short synthetic recording was used.
- Synthetic speech does not represent the acoustic complexity of clinical conversations.
- Request durations are not directly comparable across different API workflows.
- Some providers do not return independently verifiable model versions.
- Full-length consultation audio compatibility remains to be tested.
- Actual Google Cloud and Azure request costs remain pending billing verification.
- Regional processing alone does not establish data protection compliance.
- Provider-specific retention, training and institutional requirements require further review.

## 6. Next steps

- Complete the remaining open-model development benchmarks.
- Verify API pricing and full-length audio compatibility.
- Complete provider-specific data-handling eligibility assessments.
- Benchmark eligible API configurations using the same 12 development cases and scoring protocol.
- Compare WER, CER, clinical transcription errors, processing requirements and cost.
- Select and justify the final open-model and API configurations before accessing the reserved evaluation cases.

No final ASR model selection has been made.