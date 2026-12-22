# VibeVoice-ASR Development Feasibility Findings

**Date:** 22 December 2026

**Experiment ID:** `vibevoice_asr_hf_dual_t4_bf16_feasibility_v1`

## 1. Investigation objective

Investigate the suitability of VibeVoice-ASR for clinical
conversation transcription, timestamp generation and speaker
diarization under the available computing constraints.

## 2. Model details

- Model: microsoft/VibeVoice-ASR-HF
- Revision: f22241c2062b3b25272bf117397e03d73381037a
- Hugging Face model creation date: 2 March 2026
- Licence: MIT
- Published checkpoint weight size: 15.52 GiB
- Hardware: Two Tesla T4 GPUs
- Successful precision: BF16
- Attention implementation: Eager
- Native timestamp granularity: Segment
- Native word timestamps: Not available in tested output

## 3. Model selection rationale

VibeVoice-ASR was investigated as a recent open-weight ASR
candidate offering integrated transcription, speaker
identification and segment timestamps.

These capabilities are relevant to clinical conversations,
where distinguishing doctor and patient statements is
important for downstream clinical record generation.

## 4. Corrective execution investigations

### FP16 inference

FP16 loading succeeded, but inference generated repeated
punctuation instead of valid transcription.

Numerical diagnostics identified non-finite values in later
language model activations and output logits.

FP16 was therefore unsuitable in the tested configuration.

### BF16 inference

The same original checkpoint was loaded in BF16.

Numerical regression reported no NaN or infinite values
in 43,338,240 output logits for the smoke test.

BF16 inference was retained.

### Generation termination

The loaded generation configuration did not provide the
expected EOS token ID.

The published EOS and PAD token IDs were explicitly
provided during generation.

This corrected the short-audio generation termination issue.

## 5. Short-audio feasibility

Recording: day1_consultation08_doctor.wav
Interval: 30-60 seconds

- Audio duration: 30 seconds
- Inference runtime: 12.29 seconds
- Real-time factor: 0.4096
- Generated tokens: 150
- EOS generated: Yes
- JSON parsing: Successful
- Native segments: 3
- Structural timestamp validation: Pass
- Qualitative timestamp alignment: Fail

The overall transcription reasonably matched the speech.
However, reviewed extracted segments did not consistently
contain the words assigned to their timestamp intervals.

## 6. Full-length recording feasibility

Consultation: day3_consultation06

### Doctor recording

- Audio duration: 228.6 seconds
- Inference runtime: 108.51 seconds
- Real-time factor: 0.4747
- Generated segments: 30
- Speech segments: 19
- Noise segments: 11
- Lexical word count: 399
- Invalid timestamp intervals: 0
- Overlapping segment pairs: 0

The original validation incorrectly required speaker IDs
for model-labelled non-speech segments.

A processing correction allowed standalone noise segments
without speaker IDs while preserving all original evidence.

Corrective structural validation passed.

This did not establish actual timestamp alignment accuracy.

### Patient recording

- Audio duration: 228.6 seconds
- Inference runtime: 170.28 seconds
- Real-time factor: 0.7449
- Generated tokens: 2049
- EOS generated: Yes
- JSON parsing: Fail

A diagnostic-only syntax correction recovered 59 segments.

Additional problems included:

- Two invalid timestamp intervals
- Five backward movements in segment start times
- Seven overlapping consecutive segment pairs
- Five distinct repeated speech texts

The original generated output was preserved.

The diagnostic correction was not used for benchmark scoring.

## 7. Mixed-audio speaker diarization feasibility

Consultation: day3_consultation06

The original synchronized doctor and patient channels were
combined with equal weights into a synthetic mono recording
covering the first 120 seconds.

Results:

- Audio duration: 120 seconds
- Inference runtime: 128.12 seconds
- Real-time factor: 1.0676
- Generation token budget: 1696
- EOS generated: No
- Generation limit reached: Yes
- JSON parsing: Fail

The initial raw output contained two speaker IDs.

Manual listening indicated reasonably consistent
transcription, speaker identification and timestamps
during approximately the first 40 seconds.

Subsequent output contained unsupported repetitions,
repeated conversation passages and timestamps extending
beyond the actual audio duration.

The 40-second boundary is a qualitative observation,
not a quantitative diarization or transcription score.

Formal diarization error rate was not calculated.

## 8. Research decision

VibeVoice-ASR demonstrates potential through integrated
transcription, speaker identification and timestamp output.

However, the tested configuration exhibited significant
reliability limitations during full-length and mixed-audio
generation.

The model will not advance to the final ASR shortlist
under the current configuration.

This decision is specific to the tested checkpoint,
software, hardware and inference settings.

Shorter chunk-based processing and alternative inference
backends remain untested alternatives.

## 9. Benchmark eligibility

- Primary interval-based WER/CER: Not eligible.
- Supplementary full-transcript WER/CER: Not completed.
- Comparative feasibility assessment: Included.
- Qualitative speaker diarization assessment: Included.
- Reserved evaluation consultations: Not accessed.

No numerical WER or CER result is assigned.

## 10. Reproducibility evidence

Executed notebook:

`notebooks/Kaggle_ASR_VibeVoice_Development_V1_Executed.ipynb`

Evidence archive:

`results/asr/archives/vibevoice_feasibility_evidence_v1_COMPLETE.zip`

Archive SHA256:

`a125b96857ec6972c5a10338f696e58b9145fb439f117c600764467107d55f2a`

Evidence directory:

`results/asr/vibevoice_feasibility_evidence_v1/`

Evidence payload files: 29, plus manifest.

Investigation status: Complete.

Full development benchmark status: Not performed.