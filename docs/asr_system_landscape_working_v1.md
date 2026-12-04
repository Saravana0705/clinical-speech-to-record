# ASR landscape: initial research notes

4 December 2026. AI-assisted personal research draft. Not a submitted progress report, completed systematic review, or final model selection. No new inference or paid API calls were performed to prepare this document.

## Decision to make

Which open model and external API configuration provide the most useful accuracy, clinical-detail preservation, runtime and cost tradeoff for this thesis? The signed proposal supports two principal ASR configurations, with an additional configuration only if justified. Surveying more systems does not require benchmarking every system. Preserve the existing small.en results as a historical baseline.

The selection must be explained using evidence, access and measurable requirements. Hardware convenience explains an initial baseline; it cannot establish the best model.

## Evidence available in this project

- Twelve development cases have small.en CPU int8 outputs. Clear-interval pooled WER is 13.11%, CER 8.80%; 40.46% of annotated speaker-time was excluded by the uncertainty-interval policy. These are development results under that policy, not full-audio accuracy.
- A three-case exploratory comparison of CPU small.en, GPU small and GPU medium produced WER 11.20%, 11.75% and 11.24%, respectively. This small, error-selected sample does not establish a general winner or compare independent model families. GPU medium corrected one checked negation example; that is useful qualitative evidence, not proof of overall superiority.
- Existing speaker roles come from separate doctor/patient recordings. This does not measure diarization performance.
- Forty-five reserved cases remain untouched. Do not select or tune models on them.

## Initial candidate matrix

The entries below are research candidates, not a commitment to run all of them. Provider/model-card claims are not independently verified clinical results. Recheck exact availability and versions before execution.

| System | Access and reason to investigate | Evidence and limits | Outstanding decision gates |
| --- | --- | --- | --- |
| Existing small.en CPU int8 | Open weights; already measured on all 12 development cases | Reproducible project baseline; older, small Whisper configuration | Retain historical results; do not call it state of the art or the selected winner |
| Whisper large-v3-turbo | Open weights; stronger Whisper-family candidate for the proposed open/API comparison | Official card describes an 809M model with a reduced decoder for speed; general design evidence, no project clinical result [S1] | Exact weight revision, implementation, T4 feasibility, word timing and decoding configuration |
| Parakeet TDT 0.6B v3 | Open weights; alternative architecture helps check whether a Whisper-only shortlist is too narrow | Official card describes a 600M multilingual ASR model [S2]; clinical suitability remains untested | Runtime/dependency setup, licence, timestamp output, memory, English clinical dialogue performance |
| Canary 1B v2 | Open weights; another non-Whisper alternative | Official card documents ASR and translation with timestamp support [S3]; no project result | Whether it adds enough value beyond the other open candidates to justify setup and GPU time |
| Deepgram Nova-3 | Hosted API; general-purpose external comparator | Current official model catalogue and prerecorded API docs provide model and word-timing information [S4–S6] | Actual account access, model/version identifier, English variant, billing, privacy terms and input policy |
| Amazon Transcribe Medical | Hosted API; domain-specific comparator with directly relevant prior PriMock57 research | Official service supports medical transcription; US English only. Batch conversation configuration requires care [S7–S8] | Accent/language suitability, region, account/S3 setup, pricing, timestamps and fair use of separate speaker recordings |
| OpenAI GPT-Transcribe | Hosted API; current documented transcription option | Official current model page names gpt-transcribe [S9]. No project clinical measurements | Stable version reporting, word timestamps and scoring compatibility, access, cost and data handling. Do not assume legacy-model features apply |

## Relevant clinical comparison evidence

Adedeji, Joshi and Doohan (2024) compared six ASR systems on PriMock57, including medical and general services. Their reported general WER table places Amazon Transcribe Medical at 10.12% ± 2.38 and Whisper 1 at 12.14% ± 3.40 [S10, Table 6]. This makes a medical API worth investigating. It does not show that today's API will beat our baseline: versions, preprocessing, aggregation and evaluation coverage differ. Do not place those numbers beside our 13.11% as a fair head-to-head result. Their LLM transcript correction is also a separate intervention from raw ASR benchmarking.

## Research still needed before closing the survey

This is deliberately an initial matrix, not an exhaustive account of the field. Extend the search to current Google Cloud, Azure, Soniox and AssemblyAI offerings and relevant open clinical ASR systems. For each, record a current primary source or mark the entry unverified. Trace recent clinical benchmark papers and general benchmark papers separately. Record search dates, queries, inclusion criteria and reasons for excluding systems. An older paper identifies relevant systems and research questions; it cannot establish the current state of the art.

For every shortlisted system, record: exact model/version, published evaluation datasets and metrics, independent versus vendor evidence, language/accent support, timestamp capability, licence/access, deployment location, resource requirements, audio billing, retention terms, and inclusion/exclusion reason. A self-hosted model executed on Kaggle still processes audio in the cloud.

## Provisional selection procedure

1. Finish the evidence matrix before declaring a preferred system. Narrow to two open candidates and two API candidates for feasibility checks; these are not full benchmark runs.
2. Use development data only for a small, predeclared compatibility check. Log setup failures and resource limits. Do not tune separately against each known clinical error until it disappears.
3. Select one open and one API configuration for the main comparison, explaining why each is suitable and why alternatives were excluded. A third main system requires a specific research benefit and sufficient time/budget.
4. Freeze preprocessing, scoring, model configuration and decision criteria. Compare the selected systems on all twelve development cases. Revisit the final reserved evaluation only after development choices are fixed.
5. Report tradeoffs and uncertainty. If no model clearly dominates, report that rather than manufacture a single winner.

## Sources checked 4 December 2026

- S1: https://huggingface.co/openai/whisper-large-v3-turbo — official model card.
- S2: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 — official model card.
- S3: https://huggingface.co/nvidia/canary-1b-v2 — official model card.
- S4: https://developers.deepgram.com/docs/models-languages-overview — official catalogue.
- S5: https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded — official API reference.
- S6: https://developers.deepgram.com/guides/fundamentals/model-metadata — official version metadata guidance.
- S7: https://docs.aws.amazon.com/transcribe/latest/dg/transcribe-medical.html — official service documentation.
- S8: https://docs.aws.amazon.com/transcribe/latest/dg/batch-medical-conversation.html — official conversation setup.
- S9: https://developers.openai.com/api/docs/models/gpt-transcribe — official current model page.
- S10: https://arxiv.org/html/2402.07658v1 — Adedeji et al., The Sound of Healthcare (2024), primary research preprint; not independent of every provider (authors list Google Cloud affiliation).
