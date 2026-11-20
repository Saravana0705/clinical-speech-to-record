# Kaggle SOAP comparison setup

Your Windows repository remains the source of truth. Kaggle runs an exported,
checksum-checked snapshot; no GitHub clone, credentials or continuous sync is
needed. Changes to prompts/code should be made locally, committed, then exported
again as a new snapshot. Download generated results back to the local project.

## 1. Place the supplied files manually

Extract the ZIP and put each file at the matching path under the repository root:

| Supplied file | Local repository destination |
|---|---|
| src/run_soap_kaggle.py | src/run_soap_kaggle.py |
| tests/test_soap_kaggle.py | tests/test_soap_kaggle.py |
| notebooks/Kaggle_SOAP_7B_14B.ipynb | notebooks/Kaggle_SOAP_7B_14B.ipynb |
| docs/kaggle_soap_gpu_setup.md | docs/kaggle_soap_gpu_setup.md |

These are new files. Preserve any existing files with the same names before
replacing them. Existing CPU runners, prompts, schemas and model locks are not
modified by this setup.

## 2. Verify and commit locally

Run in the activated Python venv, from the clinical-speech-to-record root:

```powershell
python .\tests\test_soap_kaggle.py
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed.' }

git add -- src/run_soap_kaggle.py tests/test_soap_kaggle.py notebooks/Kaggle_SOAP_7B_14B.ipynb docs/kaggle_soap_gpu_setup.md
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Staged check failed.' }
git diff --cached --stat
```

Check that the staged list contains only the four intended new files, then:

```powershell
git commit -m "Add portable Kaggle SOAP GPU comparison"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed.' }
git status --short
```

The final status should be empty. If unrelated work appears, preserve it and
handle it separately. The exporter requires a clean tree and refuses an existing
export ZIP. The commit hash will identify the experiment snapshot.

## 3. Export the development snapshot

```powershell
python .\src\run_soap_kaggle.py export `
  --output "$env:USERPROFILE\Downloads\kaggle_soap_dev_bundle.zip"

if ($LASTEXITCODE -ne 0) { throw 'Export failed; share the error.' }
```

The export uses a fixed file allowlist: the portable runner, split configuration,
V3 prompt, SOAP schema v2, existing 7B model identity, and input/request/metadata
files for these four completed CPU baseline runs:

| Case | Existing input/baseline run ID | Conditions |
|---|---|---|
| day2_consultation07 | devcheck_20261117_01 | reference and asr |
| day3_consultation06 | devcheck_20261120_01 | reference and asr |

The exporter checks that each CPU request matches its prepared input, the current
V3 prompt, schema, fixed decoding settings and existing 7B identity. Missing or
changed files stop export rather than silently rebuilding a different baseline.
Checksums of every exported file and the project commit go into the manifest.
It does not recursively upload the repository. Audio, Git internals, credentials,
the broader dataset, coverage checklists and reserved evaluation data are not
included. The split configuration does contain the full list of split IDs.

## 4. Create the Kaggle input dataset and notebook

1. On Kaggle, create a new **Private Dataset** and upload only
   `kaggle_soap_dev_bundle.zip`. Keep this input dataset private.
2. Create a **Private Notebook**. Use **File → Import Notebook** to import
   `notebooks/Kaggle_SOAP_7B_14B.ipynb` from your local project.
3. Add the private input dataset to that notebook using its data/input panel.
4. In notebook Settings, enable **Internet** and an NVIDIA GPU. Prefer a T4
   option if offered; the notebook selects GPU index 0 for both models. A second
   T4 is not automatically used by this experiment.
5. Run cells in order. Keep `RUN_REMAINING = False`. No model weights need to
   be downloaded to your laptop.

Kaggle may automatically extract the uploaded ZIP into the dataset. The notebook
handles either the ZIP or a single extracted export_manifest.json tree.
It verifies the snapshot before importing its runner.

## 5. First check: only two SOAP generations

The default notebook scope is:

1. Inspect GPU and temporary disk; install the JSON-schema validator.
2. Install/start Ollama from its official installer and record the runtime.
3. Download Qwen2.5:7b (about 4.7 GB), verify its digest against your CPU baseline,
   and generate **Day3 ASR** with the original V3 messages/schema.
4. Download Qwen2.5:14b (about 9 GB), record its full digest and require Q4_K_M,
   then generate the **same Day3 ASR** input on the same GPU runtime.
5. Save the results ZIP. Remaining paired cases are disabled until this first
   result is checked.

Both models retain temperature 0, seed 20261013, num_ctx 16384, num_predict 3072,
and num_thread 4. The old num_gpu=0 CPU override is omitted so Ollama can use the
GPU. Keep-alive is extended for inspecting actual model residency. Those are
execution changes, recorded explicitly. No full GPU offload claim is made from
VRAM presence alone. The runner refuses generation if it cannot confirm GPU
memory residency. It records before/after residency and server logs for checking.

The official installer's current release is the default; an explicit version can
be set in the notebook before installation. The GPU runtime is locked within the
result directory. It may differ from Ollama 0.40.15 on Windows, which is why the
7B GPU control is rerun. Do not interpret CPU/GPU output differences as model-size
effects. Only compare 7B and 14B within this matched GPU session first.

There is no speed or quality guarantee. Installation, model downloads and memory
availability still need a real Kaggle session check. If install, model identity,
GPU residency, memory or validation checks fail, preserve the logs and send the
error. Do not lower context or switch quantization for only one model to force a
run through. Avoid leaving an idle GPU session active.

## 6. Download and return results

Download `/kaggle/working/soap_gpu_results.zip` from the notebook's file/output
panel. A checkpoint is refreshed after each completed or failed inference.
Return the ZIP to ChatGPT. No Excel review is needed for this initial check.

Keep the downloaded archive locally, for example under
`results/soap/kaggle_gpu_comparison_v1/`, and retain a saved notebook version for
the execution record. Do not overwrite existing CPU results. Stop the Kaggle
session after saving/downloading outputs to release the accelerator.

The results include each request, raw response, candidate SOAP, technical
validation, input/prompt/schema hashes, model identities, export commit, runtime,
GPU snapshots and logs. Technical PASS does not establish factual correctness.
The helper records preload, generation and whole-run times separately; do not
compare warm generation-only times with old CPU times that included loading.

## Decision after the first two results

Use the already frozen Day3 checklist to compare unsupported statements,
citations, omissions, SOAP placement and preserved uncertainty/status. A larger
model is a candidate, not an assumed improvement. If it helps, run the remaining
development pairs unchanged; otherwise reconsider the method before spending
more quota. Keep all 45 evaluation-reserved cases untouched.

## Validation performed here

Seven offline tests passed with synthetic data and mocked API/GPU responses:
allowlisted export/checksum replay; dirty-tree and overwrite refusal; prompt
drift rejection; preservation of messages/schema/decoding controls; detection of
invalid citations and truncation; and simulated GPU execution with checkpoint,
overwrite protection and refusal of CPU fallback. All notebook Python cells
parse. No actual Kaggle/Ollama GPU execution or clinical-quality validation was
performed in this workspace.

Official references checked on 20 November 2026:
- https://www.kaggle.com/docs/datasets
- https://www.kaggle.com/docs/notebooks
- https://docs.ollama.com/linux
- https://docs.ollama.com/gpu
- https://docs.ollama.com/api/ps
- https://docs.ollama.com/api/chat
- https://ollama.com/library/qwen2.5
