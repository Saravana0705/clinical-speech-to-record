# Source-grounded draft revision: development experiment

Personal AI-assisted experiment notes and code guidance, not a supervisor report or a clinician-adjudicated evaluation. Selected observations below were checked against the exact source requests in soap_devexpand_v3_results_COMPLETE.zip. They are not an exhaustive error-rate calculation.

## Findings from the six new V3 outputs

| Input | Selected finding | Source check |
|---|---|---|
| Day1 reference | Subjective items 3 and 9 are exact duplicates. | Both repeat no spots, fever or sweating from patient_0021. |
| Day1 reference | Long-hours detail is absent from its cited turns. | Subjective 5 cites patient_0025/0027, while long hours occur in patient_0029. |
| Day1 ASR | Emollient plan has the wrong citation. | Plan 2 cites asr_turn_0102; the advice is in asr_turn_0103. |
| Day1 ASR | General painkiller statement cites an unclear drug token. | Plan 4 cites asr_turn_0107 (“Paratitible”), while asr_turn_0108 explicitly says painkillers would not help. |
| Day1 ASR | “No other medications” does not preserve the source contradiction. | asr_turn_0041 says no medication; asr_turn_0053–0055 later discuss a current medicine with an unclear name. Do not silently choose one account. |
| Day1 ASR | Living-alone assertion is not established by its two cited turns alone. | asr_turn_0083 asks who the patient lives with; 0085 says “Live alone.” as a clinician prompt/repetition. The intervening patient answer is corrupted. |
| Day4 reference | A review flag declares clear availability information unclear. | patient_0078 explicitly says there are no antihistamines at home. |
| Day4 reference/ASR | Useful details are omitted, including past steroid use and conditional consideration of steroids after tests. | Reference patient_0086/doctor_0096 and ASR 0075/0076. Omission is distinct from inventing a current prescription; these outputs did not issue one. |
| Day5 reference | A medication assertion has incomplete/incorrect evidence and overly definite frequency. | Subjective 3 cites patient_0056 (inaudible) and patient_0066 (uncertain every-few-weeks estimate), not patient_0062 naming salbutamol. History chronology is also inconsistent elsewhere. |
| Day5 reference | Peak-flow follow-up changes the actor and loses monitoring detail. | Plan 6 says discuss with pharmacist. doctor_0132 assigns technique teaching to the pharmacist; doctor_0134 plans telephone discussion with the clinician and evening values over the next week. |
| Day5 reference | Antihistamine recommendation cites a continuation rather than the main advice. | Plan 5 cites doctor_0130 (pharmacy access); doctor_0128 gives the regular-antihistamine recommendation. Both fit the evidence budget. |
| Day5 reference/ASR | The documented patient-reported temperature value and its tension with reported fever are omitted. | Reference patient_0114/0118 and ASR 0110/0114. A patient-reported measured value must not be presented as a clinician-obtained examination finding. |

Objective is empty throughout this batch. That follows the rubric for cases with no obtained findings, but Day5 contains a patient-reported measured temperature value that should not simply disappear. The Day5 ASR output appropriately flags “subatomic” as an unclear medication name instead of substituting salbutamol from the reference.

Together with the earlier Day2/Day3 runs, 14B V3 now has reference/ASR outputs across all five original pilot consultations. This is development evidence, not completion of all 12 development cases or evaluation on the 45 reserved cases. Keep V3 as a provisional baseline; do not treat technical PASS as quality validation or declare the pipeline ready for clinical use.

## Why this next experiment

V6 did not consistently improve the first-pass results. This experiment changes the process: generate a fresh V3 control, then give a second call the same full transcript and that unverified control for revision. Model, quantization, runtime version, schema and decoding controls remain fixed. Day1 ASR and Day5 reference are selected development inputs exposing citation and action/actor errors.

The revision prompt contains no case IDs, diagnoses, expected corrections or checklist answers. It instructs the model to check source support, evidence context, negation, actors, action status, duplicate facts and omissions. Both calls use Qwen2.5 14B: the second call is not independent adjudication and can introduce errors. Revised notes are separate proposed candidates, never automatic replacements. A mechanical change audit reports changed items without claiming those changes are correct.

Proceed only if source review finds fewer material errors without worse coverage. Check at least the existing high-consequence errors, new assertions, changed medications/actions, question-answer citations and lost monitoring/follow-up details. Do not select a revision because it is shorter, more confident, or passes the JSON schema. A useful candidate would still need checks on other development inputs. No exhaustive Excel workbook is requested for this exploratory comparison.

## Place files manually

Download and extract the supplied ZIP. Place these five files at the same relative paths in the existing repository:

- prompts/soap_grounding_system_v1.txt
- src/run_soap_grounding_experiment.py
- tests/test_soap_grounding.py
- notebooks/Kaggle_SOAP_Grounding_V1.ipynb
- docs/soap_grounding_v1_setup.md

Keep the existing src/run_soap_kaggle.py. Keep the downloaded soap_devexpand_v3_results_COMPLETE.zip unchanged in Downloads. The new exporter reads that ZIP directly; you do not need to copy or extract its results into the repository. If a new destination file already exists, preserve it and inspect differences first.

## Run offline checks and commit

Run in the activated Windows venv from the repository root:

```powershell
$baseline = "$env:USERPROFILE\Downloads\soap_devexpand_v3_results_COMPLETE.zip"
python .\tests\test_soap_grounding.py --baseline-zip "$baseline"
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed. Share the error.' }

git add -- prompts/soap_grounding_system_v1.txt src/run_soap_grounding_experiment.py tests/test_soap_grounding.py notebooks/Kaggle_SOAP_Grounding_V1.ipynb docs/soap_grounding_v1_setup.md
if ($LASTEXITCODE -ne 0) { throw 'Staging failed.' }

if (Test-Path .\notebooks\Kaggle_SOAP_DevExpand_V3_executed.ipynb) {
    git add -- notebooks/Kaggle_SOAP_DevExpand_V3_executed.ipynb
    if ($LASTEXITCODE -ne 0) { throw 'Saved notebook staging failed.' }
}

git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace check failed. Share the output.' }
git diff --cached --stat
git commit -m "Add paired SOAP source-grounding revision experiment"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Inspect before rerunning.' }
git status --short
```

The seven offline tests use temporary Git repositories, mocked model services and the actual downloaded baseline ZIP. They check export scope and integrity, request controls, use of the fresh control rather than the old archived candidate, overwriting protection, missing/altered runs, GPU fallback protection, change audits, and actual notebook cells executed in order. They close the mocked server log before temporary-folder cleanup on Windows. These tests do not assess generated note quality or contact Ollama. GPU inference has not been run in ChatGPT's workspace.

The real exporter requires a clean Git tree. Inspect any pending files and preserve them deliberately before export. Ensure notebook filenames have a single .ipynb extension. LF/CRLF warnings alone are not failures. If the downloaded archive has a different filename, adjust the baseline path; do not edit its contents or bypass the checksum check.

## Export and run in Kaggle

```powershell
$baseline = "$env:USERPROFILE\Downloads\soap_devexpand_v3_results_COMPLETE.zip"
$bundle = "$env:USERPROFILE\Downloads\kaggle_soap_grounding_v1_bundle.zip"
if (Test-Path $bundle) { throw "Export already exists; preserve it: $bundle" }

python .\src\run_soap_grounding_experiment.py export --baseline-zip "$baseline" --output "$bundle"
if ($LASTEXITCODE -ne 0) { throw 'Export failed. Share the error.' }
```

The fixed allowlist exports the helper, new runner and revision prompt, plus request/raw response/candidate/metadata for the two specified old runs. It excludes audio, credentials, whole-repository contents, the review checklist and all reserved evaluation transcripts. The old archived candidates are provenance records; the revision call receives only the fresh V3 control generated in this new session, not the old candidate or manually corrected notes.

1. Create a new private Kaggle dataset from kaggle_soap_grounding_v1_bundle.zip. Keep older input datasets unchanged.
2. Create a new private notebook, import Kaggle_SOAP_Grounding_V1.ipynb and attach only this new dataset. Enable Internet and GPU T4 x2, not TPU. Keep one editor tab.
3. Run every code cell once. zstd setup, pinned Ollama 0.40.16 and the checked 14B Q4_K_M digest are included. A fresh session may redownload the same model weights.
4. Four calls run: Day1 ASR control/revision, then Day5 reference control/revision. Original and revision notes are saved separately. The two-pass process costs an additional generation call per input.
5. After **4/4 technically validated** and ZIP integrity confirmation, download **soap_grounding_v1_results_COMPLETE.zip** and the executed notebook. Retain the notebook as notebooks/Kaggle_SOAP_Grounding_V1_executed.ipynb.
6. Return the COMPLETE ZIP for checking before stopping the GPU session. No RUN_REMAINING switch or larger batch is required.

If a generation cell fails, preserve its outputs/logs rather than rerunning blindly. Existing folders are protected. A finalization-only failure does not require inference again. If the final archive already exists, download it. Schema, citation-ID and GPU checks are technical checks only; factual support and omissions remain to be compared against the supplied transcript.
