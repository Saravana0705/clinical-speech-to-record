# Extend the locked CPU ASR baseline to all 12 development cases

The inventory confirms five pilot output folders in small_en_cpu_int8_words_v2. Seven non-pilot development cases remain: day1_consultation07, day1_consultation09, day2_consultation08, day3_consultation04, day4_consultation02, day5_consultation02, day5_consultation06.

The old run_asr_pilot.py is pilot-only. This package adds a separate runner; it does not replace that script, change the split or overwrite pilot outputs. It uses the same saved model revision, CPU/int8, four threads, beam size 5, VAD settings, word timestamps and other transcription controls. It compares installed ASR package and Python versions against the existing pilot records before generation. Audio roles come from the separate doctor/patient filenames; this is not a diarization experiment.

## Place three files manually

Extract the ZIP and place its files at the same relative paths in the existing repository:

- src/run_asr_development.py
- tests/test_asr_development.py
- docs/asr_development_baseline_v1.md

Keep the existing five ASR outputs, split file, raw WAV files, model configuration and models/huggingface cache in place. Preserve any existing destination file before replacing it. No audio or model files are included in the code package.

## Verify and commit

```powershell
python .\tests\test_asr_development.py
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed. Share the error.' }

git add -- src/run_asr_development.py tests/test_asr_development.py docs/asr_development_baseline_v1.md notebooks/kaggle-soap-grounding-v1-bundle-executed.ipynb
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed. Share the output.' }
git diff --cached --stat
git commit -m "Extend locked ASR baseline to remaining development cases"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Inspect before rerunning.' }
git status --short
```

The executed notebook path above matches the current inventory; no rename is needed. If it has already been committed, git add is still safe as long as the file remains at that path. A clean working tree is required before generation. Do not delete pending work or bypass checks. The tests use tiny temporary audio/metadata fixtures and mocked model modules; they do not transcribe real audio or change the real repository.

## Run preflight once before the batch

```powershell
python .\src\run_asr_development.py --preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. Share the message before starting ASR.' }
```

Expect seven READY lines. This checks the split, model lock, pilot metadata, installed package/Python versions, absent output directories and all 14 source WAV headers. It does not load a model or perform inference. If runtime versions differ from the pilot, stop and share the message instead of mixing results or changing the environment without recording it. The model cache is checked when generation loads the exact pinned snapshot; a missing cache stops without selecting a current upstream revision or silently downloading another model.

## Generate the seven new cases locally

```powershell
$cases = @(
    'day1_consultation07',
    'day1_consultation09',
    'day2_consultation08',
    'day3_consultation04',
    'day4_consultation02',
    'day5_consultation02',
    'day5_consultation06'
)

foreach ($caseId in $cases) {
    python .\src\run_asr_development.py --case-id $caseId
    if ($LASTEXITCODE -ne 0) {
        throw "Stopped at $caseId. Preserve partial outputs and share the error."
    }
}
```

This is local CPU work, not Kaggle work. Allow time for inference and keep the machine awake while it runs; do not assume seven cases will finish in a particular time before seeing recorded runtimes. Each speaker result is saved as it completes. Final transcript/word outputs use the existing experiment directory and format, with added runner/source-baseline provenance. Do not edit or remove partial result folders to force a rerun.

After a stopped or partially completed batch, do not rerun the full list blindly or rerun the initial preflight across completed folders. Preserve successful cases and inspect failures; select only unstarted cases after checking their state. Both complete and partial existing case folders are protected from overwriting.

## Check completion

```powershell
$split = Get-Content .\configs\primock57_split_v1.json -Raw | ConvertFrom-Json
$rows = foreach ($caseId in $split.development) {
    $folder = ".\results\asr\small_en_cpu_int8_words_v2\$caseId"
    [PSCustomObject]@{
        Case = $caseId
        Transcript = Test-Path "$folder\asr_transcript.json"
        Words = Test-Path "$folder\asr_words.json"
    }
}
$rows | Format-Table -AutoSize
```

Share the console summary when the runs complete. Twelve folders or files do not establish correct content or completed WER/CER scoring; they are a generation-completion check only. Next, prepare/verify reference transcripts for the additional seven cases and extend the same scoring policy to all 12, keeping the five-case pilot report separate. No new SOAP prompt/model experiment is needed, and the 45 reserved evaluation cases remain excluded.

This closes the ASR-generation portion of the development baseline, not all Month-2 work. Metric decisions, consistent evaluation records, initial FHIR mapping/validation design, literature synthesis and the student's manually written monthly report remain separate deliverables.
