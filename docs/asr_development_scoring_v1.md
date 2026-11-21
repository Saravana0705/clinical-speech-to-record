# Development-wide reference parsing and WER/CER scoring

Twelve ASR transcript/word files now exist. This stage prepares references for the seven non-pilot development cases and scores all 12 using the current pilot policy. It does not rerun ASR, change hypotheses, tune a model, overwrite pilot references/reports or use the 45 reserved cases.

## Place three files manually

Extract the supplied ZIP and place its three files at the same relative paths in clinical-speech-to-record:

- src/evaluate_asr_development.py
- tests/test_asr_development_evaluation.py
- docs/asr_development_scoring_v1.md

Keep these four original source files unchanged; they are dependencies/provenance records checked against the versions just uploaded:

- src/parse_pilot_transcript.py
- src/score_asr_pilot.py
- src/rescore_pilot_spelling.py
- src/score_pilot_cer.py

Keep the existing data, ASR files, model metadata and results/evaluation/asr_clear_intervals_spelling_v2/pilot_wer_report.json. If an existing pilot_cer_report.json is present there, it is also checked. The existing praatio and jiwer installations are used; do not upgrade them for this step. Missing/version-mismatched dependencies are reported before scoring.

## Verify and commit

```powershell
python .\tests\test_asr_development_evaluation.py
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed. Share the error.' }

git add -- src/evaluate_asr_development.py tests/test_asr_development_evaluation.py docs/asr_development_scoring_v1.md
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed. Share the output.' }
git diff --cached --stat
git commit -m "Add development-wide reference parsing and ASR scoring"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Inspect before rerunning.' }
git status --short
```

The seven offline tests use tiny temporary TextGrid/WAV and ASR fixtures. They execute the actual original parser/V1 scorer/spelling-V2 scorer, compare parsing semantics, test same-speaker exclusions and half-open boundaries, exercise all-12 scoring and CER, protect prior outputs, and reject altered input bytes, missing word data, unknown tags and invalid timing. They do not load an ASR model, write to the real dataset or establish content quality of the user's 12 transcripts.

The real commands below require a clean Git working tree. Handle any pending files deliberately and preserve existing outputs. No new model downloads, Kaggle session, baseline ZIP from Downloads, or transcription runs are needed.

## Run the three stages

```powershell
python .\src\evaluate_asr_development.py preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. Share the error.' }

python .\src\evaluate_asr_development.py prepare-references
if ($LASTEXITCODE -ne 0) { throw 'Reference preparation failed. Preserve outputs and share the error.' }

python .\src\evaluate_asr_development.py score
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed. Preserve outputs and share the error.' }
```

Preflight checks the split, all 12 ASR records, consistent recorded ASR configurations, the source-script versions, the saved pilot report, matching jiwer version, and parsing of the seven raw reference TextGrids/WAV durations. It writes no files and does not perform audio transcription.

prepare-references writes the seven additional references to data/processed/primock57/development. The five old references stay under data/processed/primock57/pilot and are used in place. Reference interval indices, empty-interval handling, source labels, timing checks, uncertainty markers and ordering follow the original parser. If both files of an already-generated reference match the current parser and raw source exactly, they are preserved; a partial or different existing reference stops the operation.

score validates the reference/ASR identities and source hashes, applies the same retained-region selection and normalization, then requires the five pilot cases to reproduce their saved normalized texts, edit counts, excluded counts/durations, input hashes and pooled WER. CER reuses the original score_pilot_cer.py functions and checks the pilot aggregate; an existing saved pilot CER report must reproduce too. A mismatch stops without creating the new report folder. Do not bypass these checks to obtain a result.

## Outputs to retain and share

The new folder is:

```text
results/evaluation/asr_development_clear_intervals_spelling_v2/
    development_wer_report.json
    development_cer_report.json
    development_evaluation_manifest.json
    development_case_summary.csv
```

Expect 12 cases and 24 case/speaker pairs. The CSV contains per-case WER, CER, excluded annotated fraction, inference seconds, model load seconds, summed separate-speaker audio duration and RTF. The manifest records overall excluded annotated duration/fraction, source hashes, regression checks and runtime totals. Model-load time remains separate from inference time.

Package these four report files after successful scoring:

```powershell
$reports = '.\results\evaluation\asr_development_clear_intervals_spelling_v2'
$archive = "$env:USERPROFILE\Downloads\asr_development_scoring_results_v1.zip"
if (Test-Path $archive) { throw "Archive already exists; preserve it: $archive" }
Compress-Archive -Path "$reports\*" -DestinationPath $archive
Write-Host "Share this ZIP: $archive"
```

Return that ZIP and the final console summary. The report folder is protected from overwriting; do not rerun score or delete its results after success. If a write fails partway, preserve the folder and report the error. Original pilot files and reports remain unchanged.

## Policy and interpretation

The policy remains clear_intervals_spelling_v2. Whole reference intervals containing <UNSURE>, <UNIN/> or <INAUDIBLE_SPEECH/> are excluded, including any understandable words within those intervals. Hypothesis words are excluded only when their estimated midpoint lies inside a same-speaker excluded interval, with start inclusive and end exclusive. Words outside excluded intervals remain scorable, including words over otherwise empty reference regions.

Text normalization remains Unicode NFKC, lowercase, apostrophe/punctuation handling, whitespace collapse, ok to okay and alright to all right. Numbers are not converted between digits and written forms; fillers remain. CER removes whitespace from these same normalized texts. Case/speaker alignment is separate; pooled WER/CER sum edit counts and reference denominators before division, rather than averaging case percentages.

The development result remains provisional pending sufficient timing/audio review. Excluded fraction means annotated speaker time, not the fraction of a whole consultation recording. RTF uses summed doctor/patient audio-file durations, not unique wall-clock consultation time. Speaker roles come from audio filenames; these results do not evaluate diarization. WER/CER measure transcription edit distance, not clinical correctness or SOAP quality. Clinical error analysis and the other Month-2 deliverables remain separate tasks.
