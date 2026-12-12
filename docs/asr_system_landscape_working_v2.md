# ASR landscape V2 — working research notes (2026-12-12)
Not a completed systematic survey. Historical benchmark evidence does not establish accuracy of newer versions. Verify exact identifiers, licenses, rates and timestamp modes before use.

| Candidate | Rationale | Status |
|---|---|---|
| Whisper small.en | Historical baseline | completed development |
| Whisper large-v3 | Familiar architecture, larger capacity | first smoke test |
| Parakeet TDT 0.6B v2 | English, alternative architecture | proposed |
| Qwen3-ASR 1.7B / 0.6B | Alternative architecture, capacity comparison | proposed; alignment feasibility |
| VibeVoice-ASR 9B | Prior clinical benchmark evidence | conditional memory/timestamps |
| Soniox | Earlier medical benchmark evidence | exact active version pending verification |
| Deepgram Nova-3 Medical | Medical specialization | proposed |
| Gemini dedicated transcription | Timestamp-oriented alternative | exact model availability pending |
| AssemblyAI medical configuration | Medical specialization | exact model and pricing pending |
| ElevenLabs medical configuration | Medical specialization | exact model and pricing pending |
| OpenAI, Microsoft, AWS, Chirp, Cohere, Canary, Granite, Voxtral, Nemotron, ARK, Omnilingual | Alternatives | screening incomplete |

## Evidence to consult
- https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- https://github.com/Omi-Health/medical-STT-eval
- https://www.medera.info/resources/blog/medera-bh-asr
- https://huggingface.co/Systran/faster-whisper-large-v3
- See existing December literature synthesis for clinical metric research.
Public PriMock57 results are contextual evidence, not independent validation of our held-out split.
