# Controlled ASR diagnostic comparison — personal research notes

Date: 2026-11-22. The user confirmed hearing no sputum in the Day3 consultation04 doctor audio.
This updates the target phrase from transcript-only discrepancy to user audio-confirmed ASR substitution.
Git commit ec60023 retained the original three-span records. Preserve V1; the accompanying V2 record
adds the audio confirmation and does not change the transcript or baseline score.

## Question and design

Does medium.en improve the observed transcription problems, and what is its WER/CER/runtime on the same cases?
Three purposively selected DEVELOPMENT cases only: day1_consultation07, day3_consultation04, day5_consultation08.
Transcribe the entire original doctor and patient WAV for each, not cropped error spans.

| Run | Purpose | Model | Precision/device |
| --- | --- | --- | --- |
| Existing output, retained | Original baseline | Pinned small.en | Windows CPU int8 |
| New control | Establish current GPU result | Same pinned small.en revision | Kaggle GPU 0 float16 |
| New candidate | Compare model sizes within one runtime | medium.en, revision resolved once then locked | Same Kaggle GPU 0 float16 |

The GPU pair holds the explicit decoding settings, software package versions, device and precision fixed.
Use language en, transcription task, beam 5, temperature 0, VAD with 500 ms minimum silence,
condition_on_previous_text=True, word timestamps and no initial vocabulary prompt.
Package/library and model revisions/artifact hashes are saved. Both sizes use one model instance sequentially.
No reference text or targeted corrections are supplied as transcription prompts.

The first candidate revision is selected when the notebook starts and recorded as an immutable commit.
Do not call it a pre-registered medium revision or compare future reruns without checking that lock.
CUDA library versions are resolved during setup and recorded; comparisons across sessions need those records too.

## Measures and decision limits

Reproduce the original six CPU speaker scores before new generation. Apply the original clear-interval
spelling_v2 scoring function to the six GPU case runs. Save per-speaker texts/counts, pooled WER/CER,
word timestamps, per-role inference runtime and RTF. Record model loading separately from inference;
download/setup time is not included in inference runtime.
The result summary is pooled across these THREE cases, not all 12 development cases.

Inspect diabetes statement coverage, salbutamol transcription and no sputum in context after the run.
Term occurrence alone is not a clinical correctness test: attribution, uncertainty and context matter.
Do not automatically repair medication names, labels or baseline transcripts.
Reject claims of general superiority based only on these selected error cases. A promising diagnostic result
needs broader development confirmation before a final reserved evaluation. SOAP settings remain unchanged.

The CPU-vs-GPU difference includes platform, precision and runtime differences. Use the new GPU control
when interpreting the model-size comparison; it does not make the CPU baseline obsolete.
No GPU inference has been executed or benchmarked in ChatGPT's workspace. Offline tests use mocked services.

## Practical workflow

1. Activate the existing local venv. The latest prompt lacked (.venv), so check it before running Python.
2. Run the six offline tests, commit the five new files, and export the private input bundle.
3. Create a new PRIVATE Kaggle dataset from kaggle_asr_gpu_comparison_v1_bundle.zip. It contains six full
   research audio WAVs plus transcripts and code. Do not upload that large audio bundle back to ChatGPT.
4. Import notebooks/Kaggle_ASR_Small_Medium_V1.ipynb as a new private notebook, attach that dataset,
   enable Internet and GPU T4 x2. Do not select TPU. GPU 0 is used; no multi-GPU assumption is made.
5. Run cells in order. The NVIDIA library path is set before a fresh Python subprocess loads the GPU libraries.
6. If any step fails, preserve the result/checkpoint and share the error. Do not change versions/settings
   or rerun generation into an existing work folder. Model artifacts can take time to download.
7. After 6/6 technical validation and ZIP integrity messages, download the COMPLETE result ZIP and executed notebook.
   Return the result ZIP for inspection, then stop the GPU session once its contents are confirmed.

No need to keep a GPU session running during the trip. Start the comparison only when there is time to
download and preserve its results. The three-case scope avoids a full development/model sweep.

## Sources consulted 2026-11-22

- https://github.com/SYSTRAN/faster-whisper — GPU float16, CUDA 12/cuDNN 9, Linux library-path setup, generator iteration.
- https://huggingface.co/Systran/faster-whisper-medium.en — medium.en conversion model card.

This is research setup documentation, not a submitted progress report.
