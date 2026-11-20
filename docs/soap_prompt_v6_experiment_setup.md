# 14B prompt experiment: V3 versus V6

This is development code and a candidate prompt, not a progress report. GPU inference has not been run in ChatGPT's workspace. Offline tests cover export controls, request equivalence, mocked inference and execution of every actual notebook code cell in order, including final archive creation.

## Place files manually

Download and extract the supplied ZIP. Copy these five files into the same relative paths under your existing clinical-speech-to-record repository:

| ZIP path | Repository destination |
|---|---|
| prompts/soap_system_v6.txt | prompts/soap_system_v6.txt |
| src/run_soap_prompt_experiment.py | src/run_soap_prompt_experiment.py |
| tests/test_soap_prompt_experiment.py | tests/test_soap_prompt_experiment.py |
| notebooks/Kaggle_SOAP_Prompt_V6.ipynb | notebooks/Kaggle_SOAP_Prompt_V6.ipynb |
| docs/soap_prompt_v6_experiment_setup.md | docs/soap_prompt_v6_experiment_setup.md |

The existing src/run_soap_kaggle.py is a dependency. Keep it in place. Existing prompts, baselines and result folders are preserved. If any of these five new destination files already exist, retain them and inspect the difference before replacement.

## Verify locally, then commit

Run in the activated Windows venv from the repository root. These commands do not start inference:

```powershell
python .\tests\test_soap_prompt_experiment.py
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed. Share the error before continuing.' }

git add -- prompts/soap_system_v6.txt src/run_soap_prompt_experiment.py tests/test_soap_prompt_experiment.py notebooks/Kaggle_SOAP_Prompt_V6.ipynb docs/soap_prompt_v6_experiment_setup.md
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Staged whitespace check failed.' }
git diff --cached --stat
git commit -m "Add controlled 14B V3 versus V6 prompt experiment"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Inspect before rerunning.' }
git status --short
```

The exporter requires a clean working tree, including other untracked files. If git status shows pending files, inspect and handle those deliberately; do not delete them or bypass the check. Tests use temporary Git repositories and mocked model services; they do not change the real repository or contact Ollama.

## Create the small private input ZIP

```powershell
$bundle = "$env:USERPROFILE\Downloads\kaggle_soap_prompt_v6_bundle.zip"
if (Test-Path $bundle) { throw "Export already exists; preserve it: $bundle" }
python .\src\run_soap_prompt_experiment.py export --output "$bundle"
if ($LASTEXITCODE -ne 0) { throw 'Export failed. Share the error.' }
```

The new exporter reuses the previous fixed V3 export allowlist and baseline/input hash checks, adding only the new runner and V6 prompt. The export retains the same four development input pairs from the earlier bundle; the execution plan permits only Day2 ASR and Day3 reference. It contains no reserved consultation transcripts, audio, Git credentials or whole-repository copy. The split configuration retains its reserved case IDs, as before.

## Kaggle

1. Create a new private dataset, for example kaggle_soap_prompt_v6_nov26, using the new input ZIP. Do not replace the previous experiment dataset.
2. Create a new private notebook and import notebooks/Kaggle_SOAP_Prompt_V6.ipynb. Attach only the new input dataset. Enable Internet and GPU T4 x2; do not select TPU. Keep one editor tab.
3. Run every code cell once in order. The prerequisite zstd installation is included. Ollama is pinned to 0.40.16 and the 14B model digest is checked against the previous experiment. A new session may redownload the same model weights.
4. Four jobs run: Day2 ASR V3 then V6, followed by Day3 reference V6 then V3. Both prompts use unchanged schema, inputs and decoding settings. Inference refuses CPU fallback when GPU memory residency cannot be confirmed. GPU residency does not by itself prove full offload.
5. Wait for the final cell to print **4/4 technically validated** and the ZIP integrity confirmation. Download **soap_prompt_v6_results_COMPLETE.zip** from /kaggle/working. Intermediate checkpoint ZIPs may be incomplete.
6. Download the executed notebook as notebooks/Kaggle_SOAP_Prompt_V6_executed.ipynb and retain it locally. Return the COMPLETE ZIP for content checking before stopping the session. Do not launch a new full execution merely to save outputs.

No RUN_REMAINING switch or additional batch is needed. If a generation cell fails, preserve its partial outputs and share the error. Do not rerun that cell blindly: completed/partial run folders are deliberately protected from overwriting. Finalization can be rerun without inference after a final-cell-only error; if the COMPLETE archive already exists, download that archive rather than regenerating it.

## What the result will establish

This is a prompt-only development comparison. V6 uses generic examples for complete evidence and conditional action status, plus priority selection across the whole transcript. No consultation IDs, checklist answers or case-specific diagnoses are embedded in V6.

Compare full-input support separately from cited-unit support, SOAP placement and omissions. Check particularly whether treatment discussions remain conditional, each cited question-answer pair is complete, reported symptoms stay in Subjective, and important symptoms/allergy reactions/clinician concerns are retained. Any automatic technical PASS means valid structure and source IDs, not verified meaning or clinical correctness. Short source-grounded researcher spot checks are still needed before claiming quality improvements. No new exhaustive workbook is requested for this exploratory check.

Do not select V6 solely for fixing examples used to design it. A chosen candidate must also be checked on additional development consultations before the 45 reserved evaluation cases are used. Preserve failures and all V3/V6 outputs; do not edit generated JSON to make experimental results look better.
