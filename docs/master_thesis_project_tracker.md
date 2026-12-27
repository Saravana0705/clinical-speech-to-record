# Master Thesis — project tracker

**Checkpoint:** 25 December 2026 | Month 3, clinical ASR span evaluation completed
**Purpose:** Private working reference and chat handover, not a submission-ready academic report.  
**Next action:** Resume clinical JSON and SOAP generation; prepare local/API LLM benchmark.
**Owner:** Saravanakumar Andamuthuvallal (SRH Heidelberg, MSc Applied Data Science & Analytics).  
**Supervisor:** Prof. Dr.-Ing. Binh Vu.  
**Official deadline:** 15 March 2027; internal completion target 1 March 2027.  
**Repository:** https://github.com/Saravana0705/clinical-speech-to-record (private; current remote HEAD not inspected).  
**Local root:** `D:\2026\ADSA\12. Master Thesis\Project Code\clinical-speech-to-record`

## 1. Authoritative sources and working rules

- Signed `Master_Thesis_Expose_Signed(3).pdf` (identical SHA256 to the previously supplied signed copy), particularly pp. 5–6, 10–14. Treat this as the scope authority.
- `ChatGPT-1. Project Work [Oct26-Nov26]-20261221-1817.md` and `ChatGPT-2. Project Work [Dec26]-20261221-1817.md`: detailed historical technical record; use latest explicit decisions rather than earlier superseded proposals. December export ends with MedASR evidence packaging; subsequent TranscribePsy2 and V4 work is in the current chat.
- October and November AI-reference progress documents; professor email screenshots of 1–3 and 18–20 Dec; local terminal result `Pasted text(20261221-123715).txt` for V4 consolidation. These are not replacements for the actual submitted reports.
- Repository paths in this tracker are historical records or local expected paths, not independently verified remote files. Latest current source snapshot is still needed for code changes. Keep raw conversations, emails, credentials, raw data, evidence archives and private reports out of Git unless specifically intended and authorized.
- User writes supervisor reports and thesis personally; AI assists research understanding, technical implementation, review and private tracking. Every experimental claim must be grounded in evidence, not merely a successful execution.
- Windows PowerShell, VS Code, Python 3.11 local virtual environment; Lenovo i5/16 GB RAM, no local GPU; Kaggle 30 GPU hours/week; target 25–30 study h/week subject to job commitments. ASR API expenditure ceiling €50 total. No new paid API experiments until open-model review and provider eligibility are addressed.
- Give 4–5 related steps together where safe. Explicit filenames, manual download destination, checksums and local validation. Turn off GPU promptly after saving checkpoints and evidence. Avoid repeating validated experiments; retain failed configurations and separate corrective versions.

## 2. Research scope (approved exposé)

**Title:** From Clinical Speech to Structured Medical Records: Benchmarking ASR–LLM Pipelines for SOAP Note and FHIR R4 Generation.

Pipeline: audio intake (upload/record) → ASR → normalized speaker-labelled transcript → clinical fact JSON with transcript provenance → draft SOAP → human review/edits/approve/reject with logs → bounded FHIR R4 document bundle and validation. Preserve intermediates and traceability. English public/synthetic consultations only; no real patient data, medical advice, diagnosis or replacement for professional review. Clinical reviewer access not guaranteed; independent clinical validation is not a required deliverable.

| RQ | Required evidence |
|---|---|
| RQ1 ASR | WER, medical-term precision/recall, speaker-role accuracy, latency and cost; CER and timestamp diagnostics support comparison |
| RQ2 LLM | Factual correctness, clinical completeness, structural/section quality; supported facts, omissions, unsupported additions, negation, attributes; ROUGE and semantic similarity supporting measures |
| RQ3 Propagation | Reference transcript versus ASR transcript conditions on matched cases; quantify downstream change |
| RQ4 Human review/FHIR | Edit types, distance, approval time/rejection; validated bounded document, mapping coverage and unsupported fields |
| RQ5 Trade-offs | Local/open-weight vs API pipeline quality, privacy/processing location, latency, cost and compute |

Two principal local/open and API configurations per component; third only if time and evidence justify. Expanded development ASR discovery is NOT the number of final pipeline configurations. Architecture-independent ASR choice (Whisper planned initially but not mandatory). Six principal downstream conditions proposed: reference, local-ASR, API-ASR transcripts × local/API LLM. Freeze model versions, prompts, selection and protocol before held-out evaluation. ACI-BENCH is a secondary text-to-note comparison, not an ASR dataset.

## 3. Data and benchmark rules

- PriMock57: 57 consultations, 114 role-separated recordings; 12 development consultations (24 recordings, ~3.4084 h); five pilot cases within development (not an extra disjoint split); 45 reserved evaluation cases untouched. `configs/primock57_split_v1.json` is the authoritative split.
- Development cases: day1_consultation07/08/09, day2_consultation07/08, day3_consultation04/06, day4_consultation02/04, day5_consultation02/06/08.
- Existing Kaggle private input `Kaggle_ASR_Development_V1`; prior root `/kaggle/input/datasets/sarav07/kaggle-asr-development-v1`; contains `asr_development_manifest.json`, `baseline_scores.json`, `audio/`. Verify current path, manifest and hashes; do not upload reserved cases. Earlier local bundle `../kaggle_asr_development_v1_bundle.zip` SHA256 `b711f3d10331e16ab48ffa04f5529714e6b0f0694b7ecf27e3ea80585ab8fe06`.
- Primary clear-interval/spelling scoring: frozen reference interpretation, 9,893 retained words and 38,874 reference characters; ~40.46% annotated speaker time excluded, not percentage of total recording duration. Full transcript sensitivity: 16,446 reference words, 64,522 characters. Keep both; same normalization and reference sets, pooled errors instead of averaging case WER.
- Separate doctor/patient tracks provide known role labels; this is NOT automatic diarization or doctor/patient inference. Z.17 dedicated mixed-audio experiment needed; speaker clustering and role assignment evaluated distinctly.
- Record checkpoint/model revision, licence, decoding, chunk boundaries/overlap, timestamp provenance, hardware/dtype, runtime/RTF, memory, checksums, anomaly listening, evidence manifests. Never silently fabricate timestamps. Retain raw/native model evidence separately from common transcript conversion. Assess timestamp failures before using primary interval metrics. No final evaluation cases for prompt/model development.

## 4. October–November work retained

- October: dataset audit, split, small.en pilot, schemas and rubric, pilot fact/omission reviews, literature on PriMock57, ACI-BENCH and note evaluation. Pilot workbook corrections verified; use existing evidence rather than re-review blindly.
- November: 12-case small.en baseline and evaluation, exploratory CPU/GPU small/medium comparisons on three cases, error analysis, SOAP experiments including Qwen prompt/grounding development, reference/ASR conditions and review rules. 24 SOAP outputs, 23 technical passes and one citation failure in the reported run; keep failure evidence. No final LLM superiority conclusion.
- Synthetic FHIR mapping and corrected document validation succeeded with zero errors/warnings; reviewed-note export not completed. No deployed app or independent clinical validation claim.
- Evidence: `docs/evaluation_protocol_development_november_v1.md`, `docs/november_evidence_index_2026-11-27.md`, `docs/review_evidence/`, `results/evaluation/soap_devcomplete_mixed_audit_v1/`, `examples/fhir_r4/soap_document_synthetic_v2.json`, `results/evaluation/fhir_r4_synthetic_v2_retry1/`. November progress report contains detailed provenance.

## 5. December ASR status — ten full-transcript configurations

Percentages, pooled on identical 12-case/24-recording development set. Nine configurations have primary clear-interval results; ten have supplementary full-transcript results. V4 terminal full sensitivity analysis verified all 8 historical edit counts. No reserved cases scored. Values rounded; retain unrounded result CSVs for analysis.

| Model (discovery ID) | Primary WER | Primary CER | Full WER | Full CER | Decision at this checkpoint |
|---|---:|---:|---:|---:|---|
| Whisper small.en (B01/B0) | 13.11 | 8.80 | 16.22 | 11.29 | Historical baseline |
| Whisper large-v3 (O01/O1) | 12.67 | 8.84 | 14.32 | 10.21 | Corrective V3 configuration; earlier severe repetition documented |
| Parakeet TDT 0.6B V2 (O02/O2) | 12.96 | 8.80 | 15.20 | 10.52 | Chunked FP32 corrective development configuration |
| Qwen3-ASR 1.7B (O03/O3) | 11.18 | 7.32 | 11.78 | 7.79 | Retain; timestamp caveats |
| Cohere Transcribe 2 (O18) | 4.97 | 3.34 | 8.36 | 6.00 | Provisional lexical leader only |
| Cohere Transcribe 2 Nano (O19) | 6.69 | 4.83 | 10.53 | 7.87 | Competitive lightweight alternative |
| Google MedASR (O06) | 47.38 | 34.95 | 51.85 | 38.89 | Retain comparison; tested CPU FP32 CTC-derived configuration not advance |
| TranscribePsy2 0.6B (O22) | 6.44 | 4.39 | 9.32 | 6.71 | Retain competitive candidate; native timestamp structural pass, targeted listening supportive |
| Granite Speech 5.0 470M TurboCTC (O21) | 13.49 | 8.82 | 17.09 | 11.89 | CPU-feasible; timestamp limitations; not prioritized for final selection |
| Canary-Qwen 2.5B (O07) | N/A | N/A | 14.02 | 9.81 | Supplementary benchmark only; unsupported repetition and lack of word timestamps; not prioritized |

- MedASR evidence archive `medasr_development_evidence_v1_COMPLETE.zip`, SHA256 `a9af2350d8f2241746904c9275fda8b09c534e75ec734ad342d96d6e40a178d3`, manifest 136 files, 12 common transcripts, validated 0 errors. 129 long-duration warnings; max 133.68s. Do not generalize to other decoding or language-model configurations. Findings `docs/asr_medasr_development_findings_v1.md`.
- TranscribePsy2: recovered from repeated kernel crashes using checkpointed isolated workers; 80 chunks, 16 reused; archive `transcribepsy2_development_evidence_v1_COMPLETE.zip`, 206 manifest evidence files, 24 structurally valid recordings. 16,735 timestamp items, 0 invalid/out of bounds/nonmonotonic; 5 zero-duration, 4 overlapping, 2 >2s. User listened to four feasibility audios and six targeted anomaly audios; no obvious repetition, boundary loss or inflated word duration observed. This is limited targeted review, not exhaustive alignment accuracy. Findings `docs/asr_transcribepsy2_development_findings_v1.md`.
- V4 interim consolidation: 192 model-recording pairs; 96 model-case pairs; full sensitivity and historical regression 8/8 pass; statistics 56 pairwise comparisons and 16 summaries; runtime/timestamp export 192/192 pass; 17 charts in PNG and SVG (34 files) plus manifest. `results/evaluation/asr_open_model_comparison_v4/`; scripts `src/evaluate_asr_full_transcript_v4.py`, `src/analyze_asr_development_statistics_v4.py`, `src/analyze_asr_runtime_and_timestamps_v4.py`, `src/plot_asr_open_model_comparison_v4.py`. This is interim, do NOT call Z.15 final or select a winner yet. Check Git status before committing; no need to redo these results until more candidates qualify.

## 6. Expanded discovery list and exact remaining queue

December 19 discovery list: 28 configurations, B01 plus O01–O27. Discovery is not equivalent to verified benchmark inclusion. Record release/revision, architecture, size, licence (open-source vs restricted/open-weight), comparable published metrics with dataset, clinical evidence, long-form/timestamp/diarization support, compute, feasibility, decision and source. Published cross-dataset WER is not a fair single ranking. Check latest `docs/asr_system_landscape_working_v2.md`, `docs/asr_candidate_selection_v1.md`, `docs/asr_benchmark_protocol_v1.md` and any expanded matrix in repo. Some paths may have moved.

| ID | Discovery candidate / status |
|---|---|
| B01, O01–O03 | Completed above |
| O04 Qwen3-ASR 0.6B | Tested configurations excluded for inconsistent timestamps; configuration-specific |
| O05 VibeVoice-ASR | Z.13 completed; feasibility investigation only; not advanced under tested configuration |
| O06 MedASR | Completed; not advance tested configuration |
| O07 Canary-Qwen 2.5B | Z.14 completed; full-transcript benchmark only; not prioritized |
| O08 Cohere Transcribe March 2026 | Survey, distinguish from O18/O19 |
| O09 Granite Speech 4.1 | Survey |
| O10 Voxtral Mini | Survey |
| O11 Nemotron ASR | Survey |
| O12 Omnilingual ASR | Survey |
| O13 MOSS-Transcribe-Diarize | Survey |
| O14/O15 ARK-ASR 3B/0.6B | Conditional, primary-source verification pending; not guaranteed full experiment |
| O16 Parakeet v3 | Survey; do not confuse notebook development v3 with v3 model |
| O17 Whisper large-v3-turbo | Survey |
| O18/O19 | Completed above |
| O20 Granite Speech 5.0 2B | Survey/high priority historically; exact assessment to confirm, not automatic next experiment |
| O21 Granite Speech 5.0 470M TurboCTC | Z.12 completed |
| O22 TranscribePsy2 0.6B | Z.11 completed |
| O23 LFM3-Audio-2B | Survey |
| O24 MOSS-Transcribe-preview-2B | Survey |
| O25 Canary 1B Flash | Survey |
| O26 Phi-4-multimodal-instruct | Survey |
| O27 Zipformer XL 290M | Survey |

| Task | Completion condition |
|---|---|
| Z.12 Granite TurboCTC | Model/licence/revision, isolated smoke, timestamp strategy (validate BPE-CTC alignment), longest recordings, conditional 12-case run, audit and evidence | Completed |
| Z.13 VibeVoice-ASR | Completed — feasibility evidence preserved; not advanced to full development benchmark |
| Z.14 Canary-Qwen | Completed — full development execution and supplementary WER/CER evaluation; no primary timestamp-dependent scores |
| Conditional ARK/O20 | Deferred after discovery screening and timeline review; no additional open-model lexical experiments planned |
| Z.15 Expanded consolidation | Completed - V5 development consolidation and bounded Canary 1B V2 feasibility decision |
| Z.16 Clinical terminology/error evaluation | Development clinical span analysis completed on three consultations; 10 models, 253 spans; medical-term precision/recall/F1 remain separate evaluation requirements |
| Z.17 Speaker attribution | Bounded mixed-audio experiment separate from role-separated transcription; distinguish diarization vs role recognition |
| Z.18 Selection | Document criteria, evidence, limitations and open-model decision; resume eligible API development after open research complete, then choose API configuration; freeze before reserved evaluation |

Granite preflight source: https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc and https://huggingface.co/docs/transformers/main/model_doc/granite_speech5 . Current model card describes ~470M encoder-only CTC using BPE, Apache 2.0 weights, 80 ms frame granularity; documents `audio.cpp` word offsets as one inference route. Do not assume Python pipeline returns correct word timestamps. Prefer official checkpoint/inference; timestamp conversion needs separate validation. New proposed notebook `Clinical-ASR-Granite-TurboCTC-Development-V1`, CPU preflight first; final hardware/backend/dtype and chunking not frozen. Detailed reading postponed to report preparation, but essential source checks precede experiments.

## 7. Commercial ASR status and restrictions

Synthetic feasibility already performed (not PriMock57 development comparison): Deepgram Nova-3 Medical 2.55% synthetic WER, Azure MAI-Transcribe-2.5 5.85%, Google Chirp 3 21.22% with serious repetition/timestamp anomalies; tested Google configuration proposed excluded. These synthetic WER values MUST NOT be compared to PriMock57 development values. Deepgram primary and Azure secondary were provisional; not final selection. Google technical investigation completed; billing/closure documentation and actual spend need verify in repository. API development paused after professor feedback; eligibility/retention/processing terms and actual budget remain to be verified before sending any data. Public data does not equal formal institutional clearance or provider approval. Retain paid feasibility evidence. Max €50 ASR APIs total. Final API component remains in approved thesis scope.

## 8. Professor communication (verified screenshots)

- 1 December 21:44: second progress report sent.
- 2 December 11:07: professor questioned lack of state-of-the-art systems comparison and research findings; requested broad solution survey, performance on common data, best-for-use-case conclusion, research/finding/decision rather than code execution alone.
- 3 December 13:24: user replied that initial model was hardware-driven baseline, not a selected winner; promised clearer system comparisons, findings, decisions and faster benchmarking.
- 18 December: user sent clarification on API benchmarking; professor noted public dataset and explicitly requested broader recent open-source investigation before paid services, four models insufficient. Do not interpret as blanket data transfer approval.
- 20 December 18:04: user acknowledged feedback; committed to exploring more recent competitive models (considered releases since 2025) and explaining model selection reasons, research, findings and decision in upcoming monthly report. No reply received as of 21 December. No need to assume approval/disapproval. Do not send further communication without user instruction. December report should explicitly address both feedback rounds with source-linked matrix, common dataset results, feasibility/exclusions, clinical evaluation progress and justified decisions; acknowledge remaining work honestly. User authors formal text personally.

## 9. Schedule and completion gates

Original signed Gantt (p. 14): Oct–mid Nov research/dataset; Nov–mid Dec prototype; mid Nov–end Dec ASR; mid Dec–end Jan SOAP/JSON & LLM; mid Jan–mid Feb review/FHIR; Feb evaluation; mid Jan–Feb writing; 1–15 Mar revision/submission. Original detailed plan aimed main experiments by Jan 31 and draft around Feb 20. Internal Mar 1 target remains.

December 19 proposed recovery schedule (not supervisor-approved): Dec 20 expanded matrix; Dec 24 additional open experiments; Dec 28 clinical and speaker evaluation; Dec 31 target ASR selection/progress report; Jan 15 LLM development benchmark; Jan 31 application/pipeline; Feb 15 final evaluation/FHIR; Feb 28 complete draft; Mar 15 submission. Earlier Dec 19 draft allowed Jan 1–4 open selection and Jan 3–6 eligible API resumption. These are planning targets, not guarantees; reconcile at milestones, overlap LLM preparation/prototype as necessary rather than letting ASR consume all January. Do not remove scope silently.

| Remaining component | Required completion |
|---|---|
| ASR | Z.12–18 above, API decision, freeze protocol; no held-out use yet |
| LLM | Source-linked local/API survey, justify comparable candidates, reuse November schema/prompts and evaluate reference/ASR conditions; freeze versions and prompts |
| Extraction and SOAP | Clinical JSON provenance, structured validation, reference/ASR stage-aware factual/omission/negation/review metrics; use ACI-BENCH secondary comparison with proper boundaries |
| Web prototype | Audio intake, transcript views, extraction and SOAP, correction UI, approve/reject, changes + timing, export and evidence persistence |
| FHIR | Map approved note only to bounded FHIR R4 bundle, validate actual generated approved outputs; measure mapping coverage/unsupported fields and validator pass rate |
| Final evaluation | Fixed reserved set after protocol freeze; assess feasibility/manual review workload explicitly; no leakage; pipeline comparison and error propagation |
| Writing | User's own methodology/results/discussion, references, limitations, conclusions per five RQs; prepare reproducibility instructions/demo/viva; submit by 15 March |

## 10. Handover and maintenance

After each milestone append date, task ID, exact configuration, dataset split, evidence paths/hash, quantitative results, technical/clinical limitations, decision and rationale, remaining tasks, resource usage and next action. Use Git commit ID only when user reports it. Keep tracker current, not a substitute for raw evidence or research matrix. At chat transfer provide this tracker + latest source ZIP and relevant results, not every notebook. Do not claim a repo commit, GPU run or upload was performed if only instructed.

**Current next step:** Clinical JSON/SOAP implementation and LLM benchmark preparation. Z.17 and Z.18 remain pending.

### 21 December 2026 — Z.12 Granite TurboCTC completed

- Nine ASR configurations now independently benchmarked.
- Granite primary WER/CER: 13.4944% / 8.8234%.
- Granite full WER/CER: 17.0862% / 11.8905%.
- CPU FP32 inference: 1,691.64 seconds for 12,270.18 seconds of audio.
- Real-time factor: 0.1379 on Kaggle CPU.
- Timestamp quality limitation: 84.11% single-frame words.
- One confirmed boundary duplication; one uncertain long numerical span.
- No-speech reconstruction correction and regression validation passed.
- Evidence manifest: 533/533 files validated.
- Historical baseline scoring regression: 24/24 PASS.
- No reserved evaluation cases used.
- Decision: retain in benchmark; do not prioritize tested configuration.
- Findings: docs/asr_granite_turboctc_development_findings_v1.md
- V4 remains the eight-configuration interim consolidation.
- Updated nine-model consolidation deferred until Z.15.
- Next: Z.13 VibeVoice-ASR, then Z.14 Canary-Qwen.

### Z.13 – VibeVoice-ASR feasibility

Status: COMPLETE – Not advanced to full development benchmarking.

Date: 22 December 2026

- Dual-T4 BF16 inference demonstrated.
- FP16 numerical instability identified.
- EOS configuration corrected.
- Short-audio transcription demonstrated.
- Segment timestamp alignment limitations identified.
- Full doctor recording structurally validated.
- Full patient recording exhibited malformed JSON,
  invalid timestamps and repeated content.
- Mixed-audio transcription and speaker attribution
  were reasonably consistent initially but degraded
  after approximately 40 seconds.
- No WER/CER benchmark result assigned.
- Final execution evidence and findings preserved.
- Reserved evaluation consultations remain untouched.

Next action: Z.14 – Canary-Qwen feasibility investigation.

### 22 December 2026 — Z.14 Canary-Qwen completed

- Discovery ID: O07.
- Model: nvidia/canary-qwen-2.5b.
- Revision: b1469e1bba1cfe140205529c79c434ca47180960.
- Experiment: canary_qwen_2_5b_gpu_fp32_chunked_dev_v1.
- NeMo 3.1.0; Transformers 5.18.0; FP32; single T4 inference.
- 30-second chunks without overlap; greedy generation;
  maximum 256 new tokens.
- 12 development consultations; 24 recordings; 420 chunks.
- 16 reused chunks; six empty transcription chunks.
- Total audio duration: 12270.18 seconds.
- Total inference time: 1197.4673 seconds.
- RTF: 0.097592.
- Peak GPU allocation: 9.745 GiB.
- One confirmed unsupported repetitive generation anomaly
  in day5_consultation06 patient, 570–600 seconds.
- Raw anomalous transcription retained.
- No manual transcript corrections or excluded recordings.
- Archive payload integrity: 471/471 PASS.
- Archive: canary_qwen_development_execution_v1_COMPLETE.zip.
- Archive SHA256:
  d92abb14263d0309b8c2916cd944795bbd76630de63b7a77635c3b6954108cf0.
- Executed notebook:
  notebooks/Kaggle_ASR_Canary_Qwen_Development_V1_Executed.ipynb.
- Full-transcript WER: 14.0216466%.
- Full-transcript CER: 9.8075075%.
- Word errors: 2306; reference words: 16446.
- Character errors: 6328; reference characters: 64522.
- Doctor WER/CER: 10.4011% / 7.0923%.
- Patient WER/CER: 19.4614% / 14.2408%.
- Historical baseline edit-count regression: PASS.
- WER improvement over Whisper small.en: 2.2011 pp.
- Relative WER reduction: 13.5682%.
- Primary clear-interval WER/CER: N/A.
- No reserved evaluation cases used.
- Evaluation script:
  src/evaluate_asr_canary_qwen_development_v1.py.
- Evaluation evidence:
  results/evaluation/asr_canary_qwen_development_v1/.
- Findings:
  docs/asr_canary_qwen_development_findings_v1.md.
- Decision: retain supplementary benchmark results;
  do not prioritize the tested configuration.
- Nine configurations now have primary clear-interval
  results; ten have supplementary full-transcript results.
- V4 remains the historical eight-configuration interim
  consolidation; preserve it unchanged.
- Kaggle GPU session stopped.

Next action: Z.15 — consolidated open-model comparison.
Resolve remaining discovery-matrix gaps and justify further
experimental inclusion or exclusion before finalizing the
open-model development shortlist.


### 23 December 2026 — V5 consolidation and landscape checkpoint

- 29 ASR discovery entries; 28 metadata PASS,
  one checkpoint identity REVIEW, zero retrieval errors.
- 26 repositories created during 2025-2026.
- V5: nine primary and ten full-transcript configurations.
- All historical scoring and runtime regression checks PASS.
- 81 pairwise statistical comparisons PASS.
- 240 runtime and 216 timestamp recording comparisons PASS.
- 19 PNG and 19 SVG charts; corrections and hash checks PASS.
- Cohere Transcribe 2 lexical leader; Nano and TranscribePsy2
  remain competitive candidates.
- No final model selection frozen.
- O13 MOSS-Transcribe-Diarize retained for Z.17.
- O28 Canary 1B V2 retained for a bounded feasibility decision.
- Other candidates deferred with documented screening rationale.
- No reserved evaluation cases used.
- V4 preserved unchanged.
- Findings: docs/asr_open_model_comparison_findings_v5.md.
- Landscape: docs/asr_system_landscape_working_v3.md.
- Metadata: docs/asr_open_model_metadata_v3.csv.
- Evidence: results/evaluation/asr_open_model_comparison_v5/.
- Next: resolve remaining feasibility decision, then Z.16.


### 24 December 2026 - Z.15.7 Canary 1B V2 completed

- Discovery ID: O28.
- Experiment: canary_1b_v2_gpu_fp32_feasibility_v1.
- NeMo 3.1.0; single Tesla T4; FP32.
- Shortest and longest development consultations tested.
- Two consultations; four full recordings.
- Total audio duration: 2173.68 seconds.
- Total inference time: 123.2253 seconds.
- RTF: 0.05669.
- Peak recorded GPU allocation: 8.2313 GiB.
- Native word timestamps: 3051.
- Invalid and out-of-bounds timestamps: 0.
- Zero-duration words: 113.
- Timed-word text consistency: 4/4 PASS.
- Feasibility WER/CER: 22.5250% / 17.1229%.
- Predefined WER threshold: 16.9561%.
- Ranking: 9/11 on identical four-recording subset.
- Confirmed unsupported repetitive generation:
  day1_consultation07 patient, approximately 80.72-106.64s.
- Manual review: 3 accepted anomalies, 1 confirmed failure.
- Evidence archive integrity: 13/13 PASS.
- No manual transcript corrections.
- No reserved evaluation cases used.
- Full development benchmark not performed.
- Decision: retain feasibility evidence; do not advance.
- Findings: docs/asr_canary_v2_feasibility_findings_v1.md.
- Feasibility scoring:
  results/evaluation/asr_canary_v2_feasibility_v1/.
- Kaggle GPU session no longer required.

### Open-model lexical benchmarking closure

- Ten configurations with complete full-transcript results.
- Nine configurations with primary clear-interval results.
- Additional feasibility-only investigations documented.
- V5 remains the consolidated development benchmark.
- No additional open-model lexical experiments planned.
- Expected quantitative total after eligible commercial API
  benchmarking: approximately 13-14 configurations.
- Speaker attribution and diarization remain separate tasks.

Next action: Z.16 - Clinical terminology and clinical ASR error evaluation.

### 25 December 2026 - Z.16 clinical span evaluation

- Three development consultations selected by
  reference utterance count; six recordings.
- 357 reference utterances manually reviewed.
- 253 clinical spans across 12 categories.
- 70 human-approved annotation changes.
- Frozen clinical reference SHA256:
  72311168522b3145c4fc364514a31b7a6fb61cb4adc82e00e57a41be50323eae.
- Ten ASR configurations and 2530 span evaluations.
- Historical scoring regression: 60/60 PASS.
- Identical subset lexical comparison: 4647 words.
- CSRA results:
  - Cohere Transcribe 2: 81.4229% (206/253).
  - TranscribePsy2: 79.0514% (200/253).
  - Cohere Nano: 77.0751% (195/253).
  - Canary-Qwen: 72.7273%.
  - Qwen3-ASR 1.7B: 71.1462%.
  - Whisper large-v3: 69.9605%.
  - Parakeet TDT V2: 66.4032%.
  - Whisper small.en: 64.0316%.
  - Granite TurboCTC: 61.2648%.
  - MedASR: 30.0395%.
- Category, speaker and consultation analyses completed.
- Six clinical spans compared across four models.
- Targeted qualitative review: 24 comparisons.
- Six classification changes approved.
- Four exact matches, 18 meaning-preserving lexical
  errors and two meaning-changing errors.
- Adjudicated review SHA256:
  5164543817f74d4b8b0ab69762e684655bceabbd71f7221a1cd4f5ec575fac8b.
- Original review and quantitative results unchanged.
- Three charts prepared in PNG and SVG.
- CSRA is a project-defined exact span metric,
  not a substitute for semantic clinical correctness,
  medical-term precision/recall/F1 or hallucination rate.
- Qualitative examples are targeted and not representative.
- No independent clinician validation claimed.
- No reserved evaluation cases used.
- No additional GPU inference required.
- Results:
  results/evaluation/asr_clinical_span_comparison_v1/.
- Findings:
  docs/asr_clinical_span_comparison_findings_v1.md.
- Provisional shortlist: Cohere Transcribe 2,
  TranscribePsy2 and Cohere Nano.
- Whisper small.en retained as historical baseline.
- Final model selection not frozen.

Immediate next working priority:

1. Resume existing clinical JSON/SOAP implementation.
2. Prepare competitive local/API LLM benchmark.
3. Extend the existing SOAP review prototype.
4. Complete bounded Z.17 speaker attribution and
   eligible ASR API comparison/selection alongside
   downstream development.

Protect December schedule: no expansion of open-model
lexical benchmarking or exhaustive clinical annotation
unless a specific research requirement justifies it.

### 25 December 2026 - External Omi medical ASR benchmark

- Official scorer pinned and executed locally.
- 10 ASR configurations and 240 recording evaluations completed.
- Historical lexical regression: 240/240 PASS.
- Official scoring interfaces and leaderboard regression: PASS.
- Reference counts: 16474 words, 797 medical occurrences,
  42 named drugs and 10 scored medication quantities.
- Cohere Transcribe 2.0: WER 6.9686%, M-WER 5.7716%.
- Qwen3-ASR: lowest named-drug error rate, 35.7143%.
- Detailed diagnostic results and four figures preserved.
- No ASR inference repeated.
- No reserved evaluation cases accessed.
- Findings: docs/asr_omi_medical_development_findings_v1.md.

Next action: MedCAT ontology-based medical concept evaluation.

### 26 December 2026 - Deepgram commercial ASR development benchmark completed

- Expanded comparison: 10 open-model configurations and
  one commercial ASR configuration.
- Commercial model: Deepgram Nova-3 Medical.
- Model version: 2026-09-30.28661.
- European API endpoint used.
- Model Improvement Program opt-out requested.
- Development consultations: 12.
- Role-separated recordings: 24.
- Audio duration: 12270.18 seconds.
- Completed transcription recordings: 24/24.
- Strict technical passes: 23/24.
- Additional lexical-eligible recording: 1.
- Original native API responses preserved.
- Two failed upload attempts preserved.
- Connection timeout correction implemented.
- No manual transcript or timestamp corrections.

#### Development benchmarking results

| Metric | Deepgram result | Rank |
| --- | ---: | ---: |
| Project-normalized WER | 12.3373% | 5/11 |
| Project-normalized CER | 7.8175% | 4/11 |
| Omi WER | 7.8852% | 2/11 |
| Omi Medical WER | 5.3952% | 1/11 |
| Omi named-drug error rate | 33.3333% | 1/11 |
| Omi medication-quantity error rate | 10.00% | Joint 1st |

- Historical Omi model regressions: 10/10 PASS.
- Historical Omi recording regressions: 240/240 PASS.
- Combined recording evaluations: 264.
- Shared scoring profile and frozen reference board verified.
- Six combined charts generated in PNG and PDF.
- Corrective visualization V2 regression: PASS.
- Original lexical evaluation source recovered and verified.
- Estimated API cost: USD 0.8862.
- Actual billing reconciliation pending.
- Timestamp-dependent downstream suitability pending.
- Provider-side opt-out verification incomplete.
- No reserved evaluation cases used.

#### Research decision

Retain Deepgram as a commercial comparison candidate.
Cohere Transcribe 2.0 remains the observed general
transcription leader, while Deepgram achieves the lowest
observed Omi medical-word and named-drug error rates.

Differences are descriptive and do not establish
statistical superiority or clinical reliability.

#### Evidence

- docs/asr_deepgram_development_findings_v1.md
- docs/asr_api_data_handling_eligibility_v2.md
- results/asr/deepgram_nova3_medical_eu_dev_v1/
- results/evaluation/asr_deepgram_development_v1/
- results/evaluation/asr_omi_medical_comparison_v2/

#### Next actions

- Microsoft Azure commercial ASR development benchmarking,
  subject to provider-specific eligibility checks.
- Google Cloud commercial ASR development benchmarking,
  subject to provider-specific eligibility checks.
- MedCAT concept evaluation pending UMLS access.
- Final ASR shortlist and downstream dialogue reconstruction.
- All 45 reserved evaluation consultations remain untouched.


### Azure MAI-Transcribe-2.5 development benchmark

Date: 2026-12-27

- Status: Development inference and evaluation completed.
- Azure development recording checkpoints: 24/24 PASS.
- Total audio: 3.4084 hours.
- Project WER: 9.3214%.
- Project CER: 6.6225%.
- Omi WER: 7.2903%.
- Omi medical WER: 3.8896% (31/797).
- Omi named-drug error rate: 23.8095% (10/42).
- Omi medication-quantity error rate: 10% (1/10).
- Pooled RTF: 0.030686.
- Estimated API cost: USD 0.3408; actual billing pending.
- Timestamp structural anomalies: 0.
- Returned model identity/version: unavailable.
- Combined lexical comparison: 12 configurations.
- Combined Omi evaluation: 288 recording evaluations.
- Historical Omi regressions: 264/264 PASS.
- Azure currently leads medical WER and named-drug
  recognition on the development dataset.
- Final ASR candidate selection remains pending.
- Reserved evaluation consultations remain untouched.
- Findings: docs/asr_azure_development_findings_v1.md


## 2026-12-27 - Extended Clinical ASR Evaluation

Status: COMPLETE (development-stage evaluation)

Completed:

- Extended clinical span evaluation from 10 to 12 ASR configurations.
- Preserved the original 253 human-reviewed reference spans.
- Verified 2530 historical span evaluations.
- Completed 506 additional commercial span evaluations.
- Evaluated 3036 clinical span items across all models.
- Consolidated subset WER and clinical span recognition.
- Generated three clinical comparison charts in PNG and SVG.
- Corrected and visually verified all clinical charts.
- Consolidated full development and clinical subset metrics.
- Preserved reproducible evaluation and consolidation scripts.
- Documented research findings and limitations.
- No additional ASR inference or paid API requests.

Leading development findings:

- Cohere Transcribe 2.0: 81.42% CSRA.
- TranscribePsy2 0.6B: 79.05% CSRA.
- Azure MAI-Transcribe-2.5: 78.26% CSRA.
- Deepgram Nova-3 Medical: 73.91% CSRA.
- Azure achieved the lowest observed Omi medical WER
  and named-drug error rate.
- Different metrics produce different model rankings.

Outstanding:

- Remaining commercial API inclusion/exclusion decisions.
- Final ASR candidate selection and configuration freezing.
- UMLS access and MedCAT feasibility assessment.
- Downstream ASR-to-SOAP/FHIR pipeline evaluation.
- 45 reserved evaluation consultations remain untouched.

Reference:

docs/asr_clinical_span_extension_findings_v2.md

