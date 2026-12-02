# MediAgent evaluation dataset

**`mediagent_eval_dataset.json`: 4,473 cases, one file, cleaned.** This is the file the evaluator loads by default.
`golden_dataset.json` and `silver_dataset.json` are kept only as history. The 3 golden cases are merged in; the silver
cases are not (see below).

```bash
uv run python -m eval.evaluate --split dev                          # 451 cases, routine runs
uv run python -m eval.evaluate --source mtsamples --limit 100       # one source
uv run python -m eval.evaluate                                      # all 4,473 (~28 h at 23 s/case)
```

Rebuild from scratch (deterministic, seed 42, no LLM):

```bash
uv run python scripts/build_expanded_dataset.py --target 5000   # -> expanded_build/raw_expanded.json (5,000)
uv run python scripts/clean_dataset.py                          # -> mediagent_eval_dataset.json
```

## Contents

| Source | Cases | Labels |
|---|---:|---|
| `augmented_clinical_notes`: PMC case reports (AGBonnet, MIT) | 3,009 | meds: GPT-4 summary, filtered by drug lexicon and present in the note; conditions: GPT-4 summary |
| `synthetic_guideline_vignette`: built from the 5 guideline files | 1,137 | exact (generated) |
| `mtsamples`: real transcriptions | 324 | meds: drug names inside MEDICATIONS sections; conditions: diagnosis/assessment items (rule-cleaned) |
| `golden_manual`: hand-written | 3 | manual |
| **Total** (dev 451 / test 4,022) | **4,473** | |

- **Risk levels:** low 2,583 · moderate 718 · high 933 · critical 239.
- **Interactions:** 2,021 cases have at least one graded DDI, 7,531 graded pairs in total
  (major 1,186 · moderate 5,382 · minor 963). 1,130 of those pairs are tagged `needs_name_alias`.
- **Guideline topics:** 2,020 cases carry one (Hypertension 1,029 · T2D 722 · HF 519 · CKD 497 · COPD 457).

## Cleaning applied (`expanded_build/cleaning_report.json`)

| Rule | Removed |
|---|---:|
| No usable condition left after cleaning | 175 cases |
| No medication | 155 cases |
| Text shorter than 300 or longer than 8,000 characters | 128 cases |
| Case report listing more than 6 drugs (mostly past treatments, not current medications) | 65 cases |
| Synthetic case repeating an existing regimen and topic set | 7 cases |
| Exact duplicate text | 0 (removed earlier: MTSamples 4,999 -> 2,357 notes, case reports 30,000 -> 24,341) |
| Near-duplicate text (MinHash, Jaccard >= 0.7 on 5-word shingles) | 0 (detector verified: catches 20/20 planted copies with 2% of words changed) |
| Condition items that were lab values, test results, procedures, drug names or filler ("Previously healthy", "INR 1.36", "Chest x-ray...") | 1,868 items |
| Interaction pairs with severity `unknown` moved from `expected_ddi` to `ddi_unknown_severity` (kept, not scored) | 9,168 pairs |

Silver set (50) not merged: it was labelled by Gemini (the model under test) and has no risk level or topics.
The 11 silver notes that have a medication section are already included with rule-based labels.

## Schema (every case)

`case_id`, `split`, `source`, `source_id`, `description`, `raw_text`, `label_provenance`, and `expected_output` with:

- `medications_extracted`: RxNorm ingredient names (lower case).
- `medication_mentions`: names as written in the note.
- `conditions`, `expected_ddi`, `ddi_unknown_severity`, `expected_risk_level`, `expected_guideline_topics`.
- `distractor_drugs_not_current`: allergy and stopped drugs that must not be extracted (synthetic only; empty elsewhere).

Golden cases also keep `symptoms`, `abnormal_labs`, `expected_flags`, `implied_conditions` and
`expected_guideline_topics_original`.

## Validation

With perfect extraction assumed, the repo's `check_all_interactions` reproduces **6,397/6,397** graded non-alias
pairs and matches the risk level in **95.7%** of cases. The other 4.3% comes entirely from the **1,130 alias pairs**,
which the pipeline cannot find: it looks up RxNorm names (`aspirin`, `albuterol`), but DDInter stores INN names
(`acetylsalicylic acid`, `salbutamol`).

## Known limits

- Interaction and risk labels measure agreement with DDInter, not clinical truth.
- Golden cases use hand-written risk levels that do not always follow `_classify_risk`.
  Example: TC-001 is labelled critical but has one major pair, which the rules call high.
- MTSamples and case-report condition labels are still the noisiest field. Treat condition recall as indicative.
- Drug vocabulary is DDInter's (about 1,900 drugs). `finerenone` is absent from it.
- Report metrics per `source`. The synthetic notes are shorter, cleaner and dense in interactions.
- Licences: non-commercial use only (DDInter and PMC-Patients are CC BY-NC-SA; MTSamples is research use).
