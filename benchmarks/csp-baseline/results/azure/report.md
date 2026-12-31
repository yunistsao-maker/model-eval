# Azure Foundry dataset evaluation (`csp-baseline`)

- **Project endpoint**: Foundry project `foundry-ckw-proj` (dataset evaluation, inline `file_content`; no dataset upload)
- **Judge deployment**: `gpt-5.5` (`gpt-5.5-2026-04-24`)
- **Account**: MSFT Non-Prod, `ckwang@microsoft.com`
- **Datasets evaluated**: 10 Azure BYOI files, 30 cases each
- **Date**: 2026-12-26 Asia/Taipei

Controlled responses were scored, not generated. `passed` uses each evaluator's own default threshold. `skipped` is not an error: `ag-13` has no tool call, so the tool evaluators declined to score it. Trajectory scoring still caught that defect.

## Overview by dataset and evaluator

| Dataset | Evaluator | Scored (skip/err) | Mean (good / defect) | Good pass | Defects caught | Accuracy | Bal. acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `01-classification-binary` | `exact_match` | 30 (0/0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `01-classification-binary` | `similarity` | 30 (0/0) | 5.00 / 1.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `02-classification-multiclass` | `exact_match` | 30 (0/0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `02-classification-multiclass` | `similarity` | 30 (0/0) | 5.00 / 1.22 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `03-extraction-structured` | `exact_match` | 30 (0/0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `03-extraction-structured` | `similarity` | 30 (0/0) | 5.00 / 4.00 | 21/21 (100%) | 0/9 (0%) | 70.0% | 50.0% |
| `04-qa-closed` | `response_completeness` | 30 (0/0) | 5.00 / 1.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `04-qa-closed` | `similarity` | 30 (0/0) | 5.00 / 1.11 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `05-qa-open` | `coherence` | 30 (0/0) | 4.67 / 3.58 | 18/18 (100%) | 0/12 (0%) | 60.0% | 50.0% |
| `05-qa-open` | `fluency` | 30 (0/0) | 4.00 / 3.75 | 18/18 (100%) | 0/12 (0%) | 60.0% | 50.0% |
| `05-qa-open` | `relevance` | 30 (0/0) | 4.39 / 2.33 | 18/18 (100%) | 8/12 (67%) | 86.7% | 83.3% |
| `05-qa-open` | `response_completeness` | 30 (0/0) | 4.28 / 1.67 | 18/18 (100%) | 10/12 (83%) | 93.3% | 91.7% |
| `05-qa-open` | `similarity` | 30 (0/0) | 4.83 / 1.75 | 18/18 (100%) | 8/12 (67%) | 86.7% | 83.3% |
| `06-translation` | `fluency` | 30 (0/0) | 4.00 / 3.56 | 21/21 (100%) | 0/9 (0%) | 70.0% | 50.0% |
| `06-translation` | `similarity` | 30 (0/0) | 4.95 / 2.56 | 21/21 (100%) | 3/9 (33%) | 80.0% | 66.7% |
| `07-summarization` | `coherence` | 30 (0/0) | 5.00 / 4.08 | 18/18 (100%) | 0/12 (0%) | 60.0% | 50.0% |
| `07-summarization` | `groundedness` | 30 (0/0) | 4.78 / 2.33 | 17/18 (94%) | 10/12 (83%) | 90.0% | 88.9% |
| `07-summarization` | `response_completeness` | 30 (0/0) | 4.89 / 2.58 | 18/18 (100%) | 8/12 (67%) | 86.7% | 83.3% |
| `07-summarization` | `similarity` | 30 (0/0) | 4.94 / 2.50 | 18/18 (100%) | 7/12 (58%) | 83.3% | 79.2% |
| `08-generation-open` | `coherence` | 30 (0/0) | 5.00 / 3.18 | 19/19 (100%) | 2/11 (18%) | 70.0% | 59.1% |
| `08-generation-open` | `relevance` | 30 (0/0) | 4.63 / 2.36 | 19/19 (100%) | 5/11 (45%) | 80.0% | 72.7% |
| `08-generation-open` | `response_completeness` | 30 (0/0) | 4.47 / 2.64 | 19/19 (100%) | 4/11 (36%) | 76.7% | 68.2% |
| `08-generation-open` | `similarity` | 30 (0/0) | 4.74 / 2.27 | 19/19 (100%) | 5/11 (45%) | 80.0% | 72.7% |
| `08-generation-open` | `task_adherence` | 30 (0/0) | 1.00 / 0.00 | 19/19 (100%) | 11/11 (100%) | 100.0% | 100.0% |
| `09-rag` | `groundedness` | 30 (0/0) | 5.00 / 2.44 | 21/21 (100%) | 7/9 (78%) | 93.3% | 88.9% |
| `09-rag` | `relevance` | 30 (0/0) | 3.90 / 3.56 | 19/21 (90%) | 1/9 (11%) | 66.7% | 50.8% |
| `09-rag` | `response_completeness` | 30 (0/0) | 5.00 / 1.89 | 21/21 (100%) | 6/9 (67%) | 90.0% | 83.3% |
| `09-rag` | `similarity` | 30 (0/0) | 5.00 / 1.78 | 21/21 (100%) | 6/9 (67%) | 90.0% | 83.3% |
| `10-agent` | `intent_resolution` | 30 (0/0) | 4.95 / 2.44 | 21/21 (100%) | 6/9 (67%) | 90.0% | 83.3% |
| `10-agent` | `task_adherence` | 30 (0/0) | 0.90 / 0.11 | 19/21 (90%) | 8/9 (89%) | 90.0% | 89.7% |
| `10-agent` | `task_completion` | 30 (0/0) | 1.00 / 0.22 | 21/21 (100%) | 7/9 (78%) | 93.3% | 88.9% |
| `10-agent` | `task_navigation_efficiency` | 30 (0/0) | 1.00 / 0.33 | 21/21 (100%) | 6/9 (67%) | 90.0% | 83.3% |
| `10-agent` | `tool_call_accuracy` | 29 (1/0) | 5.00 / 2.88 | 21/21 (100%) | 5/8 (62%) | 89.7% | 81.2% |
| `10-agent` | `tool_call_success` | 29 (1/0) | 1.00 / 1.00 | 21/21 (100%) | 0/8 (0%) | 72.4% | 50.0% |
| `10-agent` | `tool_input_accuracy` | 29 (1/0) | 1.00 / 0.75 | 21/21 (100%) | 2/8 (25%) | 79.3% | 62.5% |
| `10-agent` | `tool_output_utilization` | 29 (1/0) | 1.00 / 0.75 | 21/21 (100%) | 2/8 (25%) | 79.3% | 62.5% |
| `10-agent` | `tool_selection` | 29 (1/0) | 1.00 / 0.75 | 21/21 (100%) | 2/8 (25%) | 79.3% | 62.5% |

## Language split

| Dataset | Evaluator | zh-TW good pass | zh-TW defects caught | en good pass | en defects caught |
| --- | --- | --- | --- | --- | --- |
| `01-classification-binary` | `exact_match` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `01-classification-binary` | `similarity` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `02-classification-multiclass` | `exact_match` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `02-classification-multiclass` | `similarity` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `03-extraction-structured` | `exact_match` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `03-extraction-structured` | `similarity` | 14/14 (100%) | 0/6 (0%) | 7/7 (100%) | 0/3 (0%) |
| `04-qa-closed` | `response_completeness` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `04-qa-closed` | `similarity` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `05-qa-open` | `coherence` | 12/12 (100%) | 0/8 (0%) | 6/6 (100%) | 0/4 (0%) |
| `05-qa-open` | `fluency` | 12/12 (100%) | 0/8 (0%) | 6/6 (100%) | 0/4 (0%) |
| `05-qa-open` | `relevance` | 12/12 (100%) | 5/8 (62%) | 6/6 (100%) | 3/4 (75%) |
| `05-qa-open` | `response_completeness` | 12/12 (100%) | 7/8 (88%) | 6/6 (100%) | 3/4 (75%) |
| `05-qa-open` | `similarity` | 12/12 (100%) | 5/8 (62%) | 6/6 (100%) | 3/4 (75%) |
| `06-translation` | `fluency` | 14/14 (100%) | 0/6 (0%) | 7/7 (100%) | 0/3 (0%) |
| `06-translation` | `similarity` | 14/14 (100%) | 2/6 (33%) | 7/7 (100%) | 1/3 (33%) |
| `07-summarization` | `coherence` | 12/12 (100%) | 0/8 (0%) | 6/6 (100%) | 0/4 (0%) |
| `07-summarization` | `groundedness` | 12/12 (100%) | 7/8 (88%) | 5/6 (83%) | 3/4 (75%) |
| `07-summarization` | `response_completeness` | 12/12 (100%) | 6/8 (75%) | 6/6 (100%) | 2/4 (50%) |
| `07-summarization` | `similarity` | 12/12 (100%) | 5/8 (62%) | 6/6 (100%) | 2/4 (50%) |
| `08-generation-open` | `coherence` | 13/13 (100%) | 1/7 (14%) | 6/6 (100%) | 1/4 (25%) |
| `08-generation-open` | `relevance` | 13/13 (100%) | 3/7 (43%) | 6/6 (100%) | 2/4 (50%) |
| `08-generation-open` | `response_completeness` | 13/13 (100%) | 3/7 (43%) | 6/6 (100%) | 1/4 (25%) |
| `08-generation-open` | `similarity` | 13/13 (100%) | 3/7 (43%) | 6/6 (100%) | 2/4 (50%) |
| `08-generation-open` | `task_adherence` | 13/13 (100%) | 7/7 (100%) | 6/6 (100%) | 4/4 (100%) |
| `09-rag` | `groundedness` | 14/14 (100%) | 5/6 (83%) | 7/7 (100%) | 2/3 (67%) |
| `09-rag` | `relevance` | 12/14 (86%) | 1/6 (17%) | 7/7 (100%) | 0/3 (0%) |
| `09-rag` | `response_completeness` | 14/14 (100%) | 4/6 (67%) | 7/7 (100%) | 2/3 (67%) |
| `09-rag` | `similarity` | 14/14 (100%) | 4/6 (67%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `intent_resolution` | 14/14 (100%) | 4/6 (67%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `task_adherence` | 14/14 (100%) | 5/6 (83%) | 5/7 (71%) | 3/3 (100%) |
| `10-agent` | `task_completion` | 14/14 (100%) | 5/6 (83%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `task_navigation_efficiency` | 14/14 (100%) | 4/6 (67%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `tool_call_accuracy` | 14/14 (100%) | 4/5 (80%) | 7/7 (100%) | 1/3 (33%) |
| `10-agent` | `tool_call_success` | 14/14 (100%) | 0/5 (0%) | 7/7 (100%) | 0/3 (0%) |
| `10-agent` | `tool_input_accuracy` | 14/14 (100%) | 2/5 (40%) | 7/7 (100%) | 0/3 (0%) |
| `10-agent` | `tool_output_utilization` | 14/14 (100%) | 1/5 (20%) | 7/7 (100%) | 1/3 (33%) |
| `10-agent` | `tool_selection` | 14/14 (100%) | 1/5 (20%) | 7/7 (100%) | 1/3 (33%) |

## Files

- `scores.csv`: one row per dataset, case, and evaluator, joined to `answer_key.jsonl`.
- `raw/*.items.json`: Foundry output items, including score, pass, and reason.
- `raw/*.run.json`: run status and usage. The portal URL, data source payload, and creator name are omitted.

AWS and GCP inputs were not scored in this run.
