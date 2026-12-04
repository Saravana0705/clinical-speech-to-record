# December benchmark action plan

4 December 2026. AI-assisted personal planning draft. Dates are targets, not claims of completion. This plan follows the supervisor's request for research, comparisons, findings and decisions. There is no need to wait for another email to begin work already covered by the proposal.

## Deliverables and timing

| Target window | Work | Evidence of completion |
| --- | --- | --- |
| 4–7 December | Extend the literature/system survey; separate clinical research evidence from vendor documentation | Source-linked comparison matrix, search log and justified shortlist; unresolved fields visible |
| 8–10 December | Resolve API access/budget; check two open and two API candidates for practical compatibility; choose principal open/API configurations | Feasibility log, cost estimate, version records and written inclusion/exclusion decisions |
| 11–17 December | Run the chosen configurations on the same twelve development consultations using a frozen scoring policy | Paired per-case results with failures, coverage, runtime and costs; no post-hoc citation/transcript repair |
| 18–20 December | Analyse differences and critical errors; document the decision | Comparison table, paired uncertainty estimates where appropriate, qualitative error examples and a reasoned recommendation |
| 21–31 December | Finalise ASR development conclusions; prepare LLM literature shortlist and benchmark protocol | Supervisor update led by findings/decisions; two justified LLM configurations for the December–January phase |

If access or setup takes longer, reduce optional experiments and document the limitation. Do not compensate by testing on reserved cases or replacing failed outputs silently. The signed plan allows ASR work through December; the goal is useful comparative evidence promptly, not a rushed claim that every benchmark is finished by mid-month.

## Fairness decisions required before scoring

- Use the same audio, speaker/channel treatment and language setting for each system. Separate known-role files are the present task. If a conversation API needs a different representation, resolve and document that difference before comparing it with isolated-speaker models. Keep any diarization experiment separate.
- The current clear-interval scorer relies on word times to exclude uncertain intervals. Check timing availability and coverage for every candidate. A system without native word times needs a justified common evaluation method, not selective exclusion from the survey. Options such as shared segmentation or common alignment require their own documented limitations. Version any changed protocol and rescore comparator outputs; never compare full-transcript WER directly with old clear-interval WER.
- Freeze text normalisation, spelling mappings, filler/number policy and scoring implementation. Preserve the existing baseline and its 40.46% annotated-time exclusion disclosure. Report evaluated reference words and excluded time for all comparisons.
- Use documented decoding settings appropriate to each architecture, fixed before the main comparison. Record exact weights/API version, precision, hardware, dependencies, timestamps and raw responses. An API alias may change; preserve available version metadata and the request date.
- Keep raw ASR separate from optional medical vocabulary hints and LLM correction. If adaptation is studied, make it an explicit additional configuration with no reserved-reference leakage.
- Record unsuccessful calls, retries, empty outputs and alignment failures in the denominator. Preserve originals. Do not rerun repeatedly until an output passes.

## Outcomes and decision rule

Primary quantitative outcome: WER under the common documented coverage policy, with S/D/I counts and per-case results. Secondary outcomes: CER, doctor/patient strata, runtime/real-time factor, failure rate, measured hardware usage where available, API cost and deployment/data-handling constraints.

Clinical-detail analysis: define a reproducible development annotation procedure for medication names, negation, dose/numbers and omissions. Keep the existing three critical spans as illustrative regression examples, not a representative clinical accuracy score. Do not claim Medical Concept WER or Clinical BERTScore has been implemented merely because the literature uses it. No independent clinician validation is currently established.

Compare paired consultations rather than treating words as independent samples. Consider a paired consultation-level bootstrap interval for the WER difference; with twelve cases it will be imprecise. Report both pooled counts and case-level patterns, and avoid declaring practical superiority from a tiny numerical difference.

Choose based on accuracy and clinical-detail preservation within the available cost/resource constraints. Set those constraints before choosing; do not invent weights after seeing results. If quality differences are uncertain, make the cost/runtime tradeoff explicit. No claim of a globally best ASR system is supported by this thesis-sized comparison.

## Keep the wider thesis scope visible

The current SOAP baseline has 24 development attempts: 23 technical passes and one preserved invalid-citation failure. Technical validity does not establish factual quality. Keep Qwen as a historical starting configuration while selecting the proposed open and API LLM alternatives from literature and access evidence. Avoid additional prompt versions until the comparative question requires them.

Reference-input versus ASR-input SOAP comparisons remain important for error propagation. Preserve review provenance: Day3 was focused, and Day4 v2 includes AI-assisted amendments rather than a new independent human review. Keep those limits in future reports.

The synthetic FHIR R4 example passed the official validator. Actual reviewed-note export, the review prototype, correction-effort evaluation and ACI-BENCH secondary work still require separate completion. Do not describe the entire end-to-end system or Month 3 as finished.

Keep the 45 reserved cases untouched until model selection and protocol decisions are frozen. Reserved evaluation can occur later if needed; the calendar must not force a premature freeze.

## Next supervisor update

Lead with: research question; systems surveyed and why the shortlist was chosen; directly comparable results; what the results mean; decision and limitations; next milestone. Include a numerical comparison table and distinguish literature results, exploratory project results and final evaluation. Do not lead with scripts, notebook counts or tests passed.

Suggested update structure for the researcher to write in their own words:

1. Which alternatives were found, and why these candidates were selected.
2. What was compared under a common protocol and on which split.
3. What changed in accuracy, critical errors, runtime and cost.
4. What decision follows, what remains uncertain and what happens next.

## Immediate next action

Review the accompanying landscape sheet and add researcher notes on the source evidence. Confirm the total available API budget and whether an existing API account/free credits are available. No paid runs have been authorised or performed in preparing these notes. After those constraints are known, prepare the shortlist and compatibility checks before generating another batch.
