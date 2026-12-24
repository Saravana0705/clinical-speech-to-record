# ASR system landscape V3

Date: 23 December 2026

Purpose: internal research and candidate-screening evidence.

## Scope

- 29 discovery entries including one historical baseline.
- 10 configurations with full-transcript development scores.
- 9 configurations with primary clear-interval scores.
- 2 additional feasibility-only investigations.
- Discovery is not equivalent to benchmark inclusion.
- Repository creation is not necessarily the official release date.
- Current metadata revisions are not frozen experimental revisions.
- Open weights do not automatically imply unrestricted use.
- No reserved evaluation cases used.

## Metadata distribution

| Repository creation year | Entries |
|---|---:|
| 2022 | 1 |
| 2023 | 1 |
| 2024 | 1 |
| 2025 | 10 |
| 2026 | 16 |

Repositories created in 2025-2026: 26/29 (89.66%).

## Discovery matrix

| ID | Model and source | Repository creation | Licence | Disposition | Rationale |
|---|---|---|---|---|---|
| B01 | [openai/whisper-small.en](https://huggingface.co/openai/whisper-small.en) | 2022-09-26 | apache-2.0 | Historical baseline | Reproducible CPU reference configuration |
| O01 | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | 2023-11-07 | apache-2.0 | Primary and full benchmark | Larger Whisper capacity; corrective configuration |
| O02 | [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | 2025-04-15 | cc-by-4.0 | Primary and full benchmark | Alternative TDT architecture; chunked FP32 |
| O03 | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 2026-01-28 | apache-2.0 | Primary and full benchmark | Competitive accuracy; timestamp anomalies retained |
| O04 | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 2026-01-28 | apache-2.0 | Feasibility only | Tested small configuration had timestamp limitations |
| O05 | [microsoft/VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) | 2026-03-02 | mit | Feasibility only | Long-audio output reliability and timestamp issues |
| O06 | [google/medasr](https://huggingface.co/google/medasr) | 2025-12-18 | Health AI Developer Foundations | Primary and full benchmark | Medical dictation adaptation; poor observed dialogue accuracy |
| O07 | [nvidia/canary-qwen-2.5b](https://huggingface.co/nvidia/canary-qwen-2.5b) | 2025-06-26 | cc-by-4.0 | Full benchmark only | No word timestamps; unsupported repetitive generation |
| O08 | [CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | 2026-03-24 | apache-2.0 | Research screening | Newer Cohere Transcribe 2 and Nano benchmarked |
| O09 | [ibm-granite/granite-speech-4.1-2b](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | 2026-04-16 | apache-2.0 | Research screening | Earlier Granite speech-language generation |
| O10 | [mistralai/Voxtral-Mini-3B-2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) | 2025-07-01 | apache-2.0 | Deferred | General speech-language architecture; lower incremental priority |
| O11 | [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | 2025-12-17 | NVIDIA Open Model License | Deferred | Streaming-focused alternative; current offline priority |
| O12 | [facebook/omniASR-CTC-3B](https://huggingface.co/facebook/omniASR-CTC-3B) | 2025-11-27 | apache-2.0 | Deferred | Multilingual model family; representative checkpoint only |
| O13 | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | 2026-05-19 | apache-2.0 | Z.17 candidate | Long-form speaker attribution and diarization |
| O14 | [Edge0/ARK-ASR-3B](https://huggingface.co/Edge0/ARK-ASR-3B) | 2026-06-22 | apache-2.0 | Conditional; deferred | Competitive general ASR results; word timing unverified |
| O15 | [Edge0/ARK-ASR-0.6B](https://huggingface.co/Edge0/ARK-ASR-0.6B) | 2026-05-25 | apache-2.0 | Conditional; deferred | Compact ARK variant; word timing unverified |
| O16 | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 2025-08-04 | cc-by-4.0 | Research screening | Parent model of evaluated TranscribePsy2; equivalence not assumed |
| O17 | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 2024-10-01 | mit | Deferred | Whisper efficiency variant; lower incremental priority |
| O18 | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2026-12-04 | apache-2.0 | Primary and full benchmark | Observed lexical leader; selection not frozen |
| O19 | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 2026-12-04 | apache-2.0 | Primary and full benchmark | Competitive lightweight configuration |
| O20 | [ibm-granite/granite-speech-5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | 2026-10-07 | apache-2.0 | Conditional; deferred | Keyword biasing relevant; comparable word timing unverified |
| O21 | [ibm-granite/granite-speech-5.0-470m-turboctc](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 2026-08-04 | apache-2.0 | Primary and full benchmark | Compact CPU model; CTC word timing limitations |
| O22 | [qvac/TranscribePsy2-0.6B](https://huggingface.co/qvac/TranscribePsy2-0.6B) | 2026-12-01 | apache-2.0 | Primary and full benchmark | Competitive recent lightweight configuration |
| O23 | [LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | 2026-09-08 | LFM 1.0 | Deferred | General audio model; custom licence and backend |
| O24 | [OpenMOSS-Team/MOSS-Transcribe-preview-2B](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-preview-2B) | 2026-06-26 | apache-2.0 | Deferred | Prioritize diarization-oriented MOSS candidate |
| O25 | [nvidia/canary-1b-flash](https://huggingface.co/nvidia/canary-1b-flash) | 2025-03-07 | cc-by-4.0 | Research screening | Native timestamps documented; consider newer Canary V2 |
| O26 | [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | 2025-02-24 | mit | Deferred | General multimodal foundation model |
| O27 | [pkufool/zipformer-xlarge](https://huggingface.co/pkufool/zipformer-xlarge) | 2026-06-25 | apache-2.0 | Identity review | Repository retrieved; original 290M designation unverified |
| O28 | [nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2) | 2025-08-04 | cc-by-4.0 | Conditional feasibility | Canary V2 supports long-form ASR and word timestamps |

## Published evidence and selection limitations

- ARK-ASR 3B and 0.6B authors report general English short-form average WER of 5.04% and 6.55%, respectively. These are not comparable with PriMock57 development WER.
- Directly comparable word-timestamp interfaces have not been established for the ARK candidates.
- Granite Speech 5.0 2B offers speech recognition and keyword biasing; it is distinct from the tested TurboCTC model.
- TranscribePsy2 is derived from Parakeet TDT v3. Publisher comparisons motivate screening decisions but do not establish relative PriMock57 performance.
- Canary 1B Flash and V2 document word-timestamp support. They are distinct from Canary-Qwen.
- MOSS-Transcribe-Diarize is retained for a separate speaker-attribution feasibility investigation.
- Untested models are not claimed to be inferior.

## Important source references

- https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- https://huggingface.co/Edge0/ARK-ASR-3B
- https://huggingface.co/Edge0/ARK-ASR-0.6B
- https://huggingface.co/qvac/TranscribePsy2-0.6B
- https://huggingface.co/blog/qvac/transcribepsy2
- https://huggingface.co/ibm-granite/granite-speech-5.0-2b
- https://huggingface.co/nvidia/canary-1b-v2
- https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize

## Unresolved items

- O27 exact original 290M checkpoint identity.
- O28 bounded feasibility decision before final ASR freeze.
- O13 mixed-audio speaker-attribution feasibility.
- Full licence and deployment-eligibility review for finalists.
- Clinical terminology and error evaluation.

## Metadata provenance

- Retrieved at: 2026-12-23T16:55:39.111867+00:00
- Metadata CSV: `results/research/asr_open_model_landscape_v3/model_metadata_v3.csv`
- CSV SHA256: f01c2d864c8a1a24cbc726f73f838dbd69f587e9d9fb8eba7ae39ba220f167d0
- Raw metadata: `results/research/asr_open_model_landscape_v3/raw_metadata/`
- 28 metadata PASS, 1 identity REVIEW, 0 retrieval errors.

This document records research screening, not final model selection.


### 24 December 2026 - O28 investigation closure

- Model: NVIDIA Canary 1B V2.
- Bounded feasibility investigation completed.
- Four full development recordings processed successfully.
- Native word timestamps available.
- Feasibility WER/CER: 22.5250% / 17.1229%.
- Predefined WER competitiveness threshold: 16.9561%.
- Accuracy criterion: FAIL.
- One confirmed unsupported repetitive generation anomaly.
- Decision: Not advanced to full development benchmarking.
- Findings: docs/asr_canary_v2_feasibility_findings_v1.md.

The historical V5 full-development comparison remains unchanged.

Ten configurations have complete supplementary full-transcript
development results, of which nine have primary clear-interval
results. Canary 1B V2 remains a feasibility-only investigation.

No further open-model lexical benchmarking is currently planned.