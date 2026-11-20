# Remaining-pilot 14B V3 development batch

This is development code and personal experiment guidance. It is not a supervisor report. GPU inference has not been tested in ChatGPT's workspace. Eight offline tests exercise real prepared source-file checks, the export allowlist, request controls, mocked inference and all actual notebook code cells in sequence, including final ZIP creation and Windows-compatible log cleanup.

## Files to place manually

Extract the supplied ZIP and copy its five files into these same relative paths in the existing clinical-speech-to-record repository:

- src/run_soap_devexpand.py
- tests/test_soap_devexpand.py
- notebooks/Kaggle_SOAP_DevExpand_V3.ipynb
- docs/soap_remaining_pilot_source_checklist_v1.md
- docs/soap_devexpand_v3_setup.md

Keep the existing src/run_soap_kaggle.py, prompts/soap_system_v3.txt, configs/soap_schema_v2.json and configs/primock57_split_v1.json. The six already prepared inputs under data/processed/soap_inputs_v1_devexpand_20261120_01 are dependencies. No existing source files, prompts or generated outputs are replaced. If a new destination file already exists, preserve it and inspect the difference before replacement.

The separate source checklist was prepared from the uploaded reference/ASR files before this new 14B batch. It is not an adjudicated gold standard or an exhaustive scoring denominator. Its 52 groups are for assistant-guided comparison, not a request for another manual workbook. It is deliberately excluded from the model export.

## Local verification and Git

Run from the repository root in the activated Windows venv:

```powershell
python .\tests\test_soap_devexpand.py
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed. Share the error.' }

git add -- src/run_soap_devexpand.py tests/test_soap_devexpand.py notebooks/Kaggle_SOAP_DevExpand_V3.ipynb docs/soap_remaining_pilot_source_checklist_v1.md docs/soap_devexpand_v3_setup.md
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }

if (Test-Path .\notebooks\Kaggle_SOAP_Prompt_V6_executed.ipynb) {
    git add -- notebooks/Kaggle_SOAP_Prompt_V6_executed.ipynb
    if ($LASTEXITCODE -ne 0) { throw 'Staging the saved executed notebook failed.' }
}

git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed. Share the output.' }
git diff --cached --stat
git commit -m "Add remaining-pilot 14B V3 development batch"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Inspect before rerunning.' }
git status --short
```

The exporter requires a clean working tree. If status shows other pending files, inspect and preserve them deliberately; do not delete files or bypass the check. Offline tests create and remove temporary Git fixtures, not real repository commits. LF/CRLF warnings from temporary fixtures are not test failures.

## Export the new private input ZIP

```powershell
$bundle = "$env:USERPROFILE\Downloads\kaggle_soap_devexpand_v3_bundle.zip"
if (Test-Path $bundle) { throw "Export already exists; preserve it: $bundle" }

python .\src\run_soap_devexpand.py export --output "$bundle"
if ($LASTEXITCODE -ne 0) { throw 'Export failed. Share the error.' }
```

The fixed allowlist contains 11 files: the new runner, its existing base helper, original V3 prompt, V2 schema, split configuration and the six prepared input JSON files. The checklist, audio, credentials, whole repository and reserved consultation transcripts are not exported. The split configuration retains reserved case IDs, as in earlier exports. Source bytes/unit counts, dataset identity, preparation-script identity, normalised V3 prompt and schema content are checked against the frozen snapshot. If checks fail, preserve the inputs and share the message rather than editing around it.

## Kaggle

1. Create a new private dataset, for example kaggle_soap_devexpand_v3_nov26, using the new exported input ZIP. Keep the older datasets intact.
2. Create a new private notebook and import notebooks/Kaggle_SOAP_DevExpand_V3.ipynb. Attach only the new dataset. Enable Internet and GPU T4 x2, not TPU. Keep one editor tab.
3. Run all code cells once in order. zstd setup is included. Ollama 0.40.16 and the previous 14B Q4_K_M digest are pinned. A fresh session may redownload the same model.
4. Six jobs run: reference and ASR for day1_consultation08, day4_consultation04 and day5_consultation08. No V6 runs or RUN_REMAINING switch are present. Schema, prompt and decoding settings remain fixed. Partial GPU memory residency is required; full offload is not assumed.
5. After **6/6 technically validated** and the ZIP integrity confirmation, download **soap_devexpand_v3_results_COMPLETE.zip** from /kaggle/working. Intermediate checkpoint ZIPs can be incomplete.
6. Download the executed notebook as notebooks/Kaggle_SOAP_DevExpand_V3_executed.ipynb and check that its cell outputs are present. Do not start another full execution merely to save.
7. Return the COMPLETE ZIP for checking before stopping the session. Once confirmed, stop the GPU session.

If a generation cell fails, keep the partial output/logs and share the error. Existing run folders cannot be overwritten. A final-cell-only error does not require generation again. If the final ZIP already exists, download it rather than rerunning inference.

## What comes after generation

Compare each output with its own condition's input and the frozen checklist. Separate whole-input support, cited-turn support, section placement, action status, ambiguity and omissions. In particular, do not repair ASR medication names from the reference transcript, invent oxygen-saturation results from planned tests, or turn possible steroid treatment into a completed prescription. Day5 does document a patient-reported temperature value, so Objective should not be mechanically forced empty.

These three cases were already in the original pilot. This expands the development evidence across all five pilot cases; it is not a held-out performance estimate or completion of all 12 development cases. The 45 reserved evaluation consultations remain untouched. Technical PASS is not factual or clinical validation. Any later quality claims still require researcher verification; no exhaustive Excel review is requested for this exploratory step.
