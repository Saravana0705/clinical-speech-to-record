# Remaining development SOAP generation — personal research setup notes

Date: 2026-11-22. Input preparation commit: accdda0b2e8fe16e0912a3f68dd9ca7e835fff21.
The uploaded preparation archive passed ZIP integrity, fourteen input checksum checks, unique unit-ID
checks and source-hash comparison with the original twelve-case ASR scoring report.

## Scope

Generate reference and original CPU-ASR notes for these seven NON-PILOT development cases:
day1_consultation07, day1_consultation09, day2_consultation08, day3_consultation04,
day4_consultation02, day5_consultation02 and day5_consultation06.
Fourteen new notes. The five existing pilot pairs remain in their original result folders.
Reserved evaluation inputs are excluded. A successful run completes baseline note GENERATION for
the twelve development cases, not semantic evaluation of all notes.

| Case | Reference units | ASR units | ASR words preserved |
| --- | ---: | ---: | ---: |
| day1_consultation07 | 175 | 225 | 2435 |
| day1_consultation09 | 113 | 107 | 1342 |
| day2_consultation08 | 133 | 118 | 1641 |
| day3_consultation04 | 97 | 81 | 1043 |
| day4_consultation02 | 166 | 145 | 1183 |
| day5_consultation02 | 131 | 131 | 1065 |
| day5_consultation06 | 142 | 131 | 1407 |

## Fixed controls

- Qwen2.5 14B, Q4_K_M, digest 7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6.
- Ollama 0.40.16 and jsonschema 4.25.1, same notebook setup as the completed prior SOAP batches.
- Original V3 system prompt and V2 JSON schema, checked against their frozen hashes.
- temperature 0, seed 20261013, num_ctx 16384, num_predict 3072, num_thread 4.
- GPU 0 residency required before and after generation; full GPU offload is not assumed.
- No manual correction of ASR, no medium.en inputs, no grounding revision and no new vocabulary prompt.
- Original reference uncertainty tags and every grouped ASR word are retained; WER exclusions are not applied.

Request message sizes range from 15,467 to 30,044 characters. These are character counts, not exact
model token counts. The runtime checks incomplete/length-stopped responses and context saturation.
If a job fails those checks, preserve it and share the error instead of changing context/output limits.

The runner records requests, raw output/response, candidate JSON, source/prompt/schema/runner hashes,
model/runtime locks, generation metrics and before/after GPU residency. Checkpoints are refreshed after
each attempted job. Existing per-job result folders are never overwritten.

## Kaggle workflow

1. Manually place only the new runner, test, notebook and these notes in the project.
2. Run local tests against the fourteen prepared inputs. Commit all new code/notebook files, then export.
3. Create a NEW PRIVATE dataset from kaggle_soap_devcomplete_v3_bundle.zip. No audio or full Git repository is included.
4. Import notebooks/Kaggle_SOAP_DevComplete_V3.ipynb into a NEW PRIVATE notebook, attach that dataset,
   enable Internet and GPU T4 x2 (not TPU), and run cells once in order. Only GPU 0 is selected.
5. Download soap_devcomplete_v3_results_COMPLETE.zip after 14/14 technical validation and ZIP integrity messages.
6. Download the executed notebook with outputs; retain one .ipynb extension. Return the COMPLETE result ZIP
   for checking before stopping. If a cell fails, preserve partial outputs before restarting or stopping.

Generation can be done in one session if you have time to save/download the result before leaving.
Otherwise keep the exported bundle and run after the trip. Do not leave a GPU session active just to hold files.

The supplied nine offline tests include a fully mocked notebook execution, frozen-request controls,
checksum/mutation checks, output preservation, GPU fallback rejection and invalid-citation/context checks.
No actual GPU inference for these fourteen new jobs has been tested in ChatGPT's workspace.
Technical PASS does not establish clinical support, good citations, absence of omissions or clinical readiness.
