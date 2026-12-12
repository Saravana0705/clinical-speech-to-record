# PriMock57 — Dataset Licence and Usage Review

Review date: 2026-12-12

## Dataset information

- Dataset: PriMock57
- Source: https://github.com/babylonhealth/primock57
- Dataset revision: cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5
- Licence: Creative Commons Attribution 4.0 International
- Licence URL: https://creativecommons.org/licenses/by/4.0/
- Research paper: https://aclanthology.org/2022.acl-short.65/

## Documents reviewed

- LICENSE.md
- README.md
- CONTRIBUTING.md
- Original PriMock57 research publication

## Findings

- The dataset contains 57 simulated primary care consultations.
- Babylon employees acted as patients using prepared medical case cards.
- The licence permits reproduction, adaptation and redistribution subject to its conditions.
- ASR benchmarking and consultation note generation are intended research applications.
- No explicit cloud-processing prohibition was identified.
- Copyright permission does not automatically establish all privacy and data-processing permissions.

## Project decisions

- Use the dataset for ASR, SOAP and FHIR research.
- Preserve the original dataset revision and predefined split.
- Keep recordings and generated transcripts outside the project Git repository.
- Use private Kaggle datasets and notebooks, subject to institutional and platform requirements.
- Include appropriate dataset attribution.
- Review individual API providers' retention, training and data-processing policies before submitting recordings.
- Do not use the 45 reserved evaluation cases for model development or selection.

## Review status

- Dataset copyright licence: Reviewed.
- Research-purpose compatibility: Confirmed.
- Kaggle platform and institutional requirements: Pending confirmation.
- Commercial API data-processing review: Pending.