# Development evaluation protocol — November checkpoint v1

Date: 27 November 2026. Personal research reference; not a submitted report.
Status: records the methods used for development work. This does not retrospectively preregister experiments or freeze the future reserved-set protocol. Source scoring reports retain their provisional timing-review status. Any later scoring-policy change must create a separate version and keep prior outputs.

## Data scope and provenance

PriMock57 dataset commit: cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5. The fixed split has 12 development cases and 45 reserved evaluation cases; the five-case pilot is a subset of development, not a held-out test. The split source is configs/primock57_split_v1.json. Keep the reserved cases outside further prompt tuning and evaluation-design decisions.

Keep original audio/transcripts, generated inputs, requests, raw outputs, candidates, metadata, model/runtime identities and hashes. A reference-input generated SOAP note is a model output, not ground truth. Preserve failed attempts and distinguish later retries or revisions.

## ASR measurement actually used

Baseline: small.en CPU int8, word timestamps; Systran/faster-whisper-small.en revision d1d751a5f8271d482d14ca55d9e2deeebbae577f. Saved output experiment: small_en_cpu_int8_words_v2. Consult saved run metadata for the exact per-case settings and software environment; do not infer them from a later local package installation.

Scoring policy: clear_intervals_spelling_v2, jiwer 4.0.0. Exclude an entire reference interval when it contains an uncertainty/unintelligibility tag; remove hypothesis words when their midpoint lies in an excluded interval for the same speaker. Boundaries are start inclusive/end exclusive. Words outside excluded intervals, including in silence, remain scorable. Align each case/speaker separately.

Normalize Unicode NFKC, lowercase, apostrophes and punctuation/whitespace under the saved policy. Canonicalize ok to okay and alright to all right. Retain fillers. Preserve written number forms rather than introducing a new post hoc number conversion. The saved normalized scoring texts and script are authoritative.

WER = summed substitutions + deletions + insertions, divided by summed reference words. CER uses the saved normalized texts with all whitespace removed, sums character edits and divides by summed reference characters. Pool edit counts across cases/speakers, not percentages. Report speaker/case breakdowns alongside the pooled estimate.

The reports reproduce the earlier five-case pilot counts/texts. All 12 development cases are scored. Around 40.46% of annotated speaker time was excluded under the whole-interval policy; that is not a fraction of unique consultation wall time and does not mean all excluded speech is unintelligible. Scores describe retained intervals, not all recorded clinical content. Full timing validation remains incomplete despite selected listening checks.

Runtime/RTF: report measured inference separately from loading/download/setup. Where the denominator sums doctor and patient WAV durations, call it speaker-audio duration; do not present it as unique consultation duration or end-to-end wall time. Compare CPU/GPU runtimes with their precision/runtime differences recorded.

Critical-span examples are descriptive, selected development examples. WER/CER treat word/character edits uniformly and do not establish clinical severity or a clinical error rate. A lower WER does not by itself justify adopting a model. The selected three-case small/medium GPU experiment is exploratory, not held-out evidence; the original CPU baseline remains the recorded baseline.

## SOAP technical checks versus semantic review

Current baseline: Qwen2.5 14B Q4_K_M, V3 prompt, schema v2, Ollama 0.40.16 for the saved GPU runs. Model digest: 7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6. Saved decoding options include temperature 0, seed 20261013, context 16384 and prediction limit 3072. Preserve exact per-run metadata, prompt/schema/input hashes and residency evidence; GPU residency does not assert full offload.

Technical checks address successful output/JSON/schema, consistency between raw and parsed candidates, citation-ID existence and saved request/provenance/runtime requirements. They do not establish support, completeness or safety. Across the current 12-case paired baseline inventory, 24 attempts were generated: 23 technical passes and one preserved invalid-citation failure. The most recent 14-attempt archive contains 13 passes and that failure; it is not a complete-pass batch.

Use docs/soap_evaluation_rubric_v1.md (supplied 23 October revision). One original JSON item is one review unit, including review flags. Keep its condition, section, position and generated citations. Judge full-input support and citation-only support separately with Yes/Partial/No/Uncertain. Citation-only support cannot borrow uncited context. A question alone is not a finding or denial. Judge ASR notes against their own ASR input; reference/audio comparison is a separate source-error investigation.

Inspect attribution, negation, quantities, timing, uncertainty, treatment status, section placement and repetition. Record overlapping categories and reasons; category counts need not sum to item totals. An unclear DOB may support a flag saying DOB is unclear; assess the statement as written. A composite flag can be partially supported when one component is clear and another ambiguous. Keep review amendments traceable.

For omissions, record each target's input recoverability and capture anywhere in the whole note separately, with supporting IDs and the reviewer/AI actor. Present/Partial/Missing capture does not establish an exhaustive omission rate unless the target set and denominator were defined independently. Day3 and follow-up Day4 targets are purposive/exploratory. Do not merge them into a population completeness score.

## Human versus AI provenance

Day3: researcher accepted eight selected item drafts and four selected omission checks; AI suggestions were visible. This is targeted researcher verification, not independent clinical evaluation.

Day4: researcher directly labeled all 29 items without draft labels. Nine rows and four omission checks were subsequently reconciled by AI at the user's request. v1 preserves the original researcher decisions. v2 preserves the amendment log and AI source IDs; newly checked AI sources are not claimed as personally read by the researcher. The other 20 rows were retained, not newly certified. Treat the combined counts as provisional mixed-provenance judgments. Do not re-export v2 through the old HTML, which drops the added provenance fields.

Broader content review of all 24 baseline notes is unfinished. The reviewed case/sample does not establish performance across all development cases. Do not report one overall clinical accuracy score or independent clinical validation from these records.

## Initial automatic metric set and limits

| Measure | Current use | Limit |
| --- | --- | --- |
| WER/CER | ASR edit counts on retained intervals | Not clinical severity; exclusion/timing/normalization sensitive |
| Inference time/RTF | Computational measurements with explicit denominators | Hardware, precision and setup differ; not total workflow time |
| SOAP technical pass/fail and citation-ID validity | Reproducibility/output checks | Valid IDs and valid JSON do not prove semantic grounding |
| Manual input/citation labels and selected omissions | Exploratory content review with actor/provenance | Not automatic metrics or independent clinical ground truth |
| FHIR validator outcome | One synthetic example under recorded R4/tool configuration | Not proof of real-note mapping, clinical correctness or a target EHR profile |

No ROUGE, BERTScore or automatic LLM-judge result is established by this checkpoint. Those measures are not silently substituted for factual support. The current automatic set is limited to the measurements above; any future semantic metric needs an explicit design and validation before reserved-set use.

## FHIR initial scope

Initial mapping is a narrative-first document Bundle with Composition first and resolvable Patient/Practitioner references. The corrected synthetic v2 example passed the saved HL7 validator run for FHIR R4 4.0.1 (exit 0, no errors/warnings, one informational All OK). Preserve example/JAR hashes and tool/package versions. This establishes that example's result under those settings. Reviewed real-note export, clinical correctness, target EHR/profile validation and general interoperability remain future work.

## Before reserved-set testing

Finish the declared semantic-review scope, record what remains unverified, predeclare handling of technical failures/retries, settle the comparison and metric definitions, then freeze the evaluation protocol before viewing reserved outputs. November development work is not a substitute for that freeze.
