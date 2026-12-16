# GCP Vertex AI Gen AI Offline Eval Report (`csp-baseline`)

- **GCP Project**: `csp-baseline-eval-2026`
- **Location**: `us-central1`
- **Datasets evaluated**: 10 (300 cases total)

## Overview by Dataset & Metric

| Dataset | Metric | Scale / Thresh | Scored (Err) | Mean (Good / Defect) | Good Pass (TPR) | Defects Caught (TNR) | Accuracy | Bal. Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-classification-binary` | `exact_match` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `01-classification-binary` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `02-classification-multiclass` | `exact_match` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `02-classification-multiclass` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `03-extraction-structured` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `03-extraction-structured` | `instruction_following_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.79 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `04-qa-closed` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `04-qa-closed` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.73 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `05-qa-open` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 0.89 / 0.00 | 16/18 (89%) | 12/12 (100%) | 93.3% | 94.4% |
| `05-qa-open` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 0.87 / 0.37 | 8/18 (44%) | 12/12 (100%) | 66.7% | 72.2% |
| `06-translation` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `06-translation` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.62 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `06-translation` | `instruction_following_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.61 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `07-summarization` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 0.94 / 0.00 | 17/18 (94%) | 12/12 (100%) | 96.7% | 97.2% |
| `07-summarization` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.62 | 18/18 (100%) | 12/12 (100%) | 100.0% | 100.0% |
| `07-summarization` | `instruction_following_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.61 | 18/18 (100%) | 11/12 (92%) | 96.7% | 95.8% |
| `08-generation-open` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 0.95 / 0.00 | 18/19 (95%) | 11/11 (100%) | 96.7% | 97.4% |
| `08-generation-open` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.53 | 19/19 (100%) | 11/11 (100%) | 100.0% | 100.0% |
| `08-generation-open` | `instruction_following_v2` | 0–1 (≥1.0) | 30 (0) | 0.99 / 0.48 | 18/19 (95%) | 11/11 (100%) | 96.7% | 97.4% |
| `09-rag` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.00 | 21/21 (100%) | 9/9 (100%) | 100.0% | 100.0% |
| `09-rag` | `general_quality_v2` | 0–1 (≥1.0) | 30 (0) | 0.99 / 0.56 | 20/21 (95%) | 9/9 (100%) | 96.7% | 97.6% |
| `09-rag` | `grounding_v3` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.22 | 21/21 (100%) | 7/9 (78%) | 93.3% | 88.9% |
| `10-agent` | `final_response_match_v4` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.11 | 21/21 (100%) | 8/9 (89%) | 96.7% | 94.4% |
| `10-agent` | `final_response_quality_v2` | 0–1 (≥1.0) | 30 (0) | 1.00 / 0.63 | 21/21 (100%) | 7/9 (78%) | 93.3% | 88.9% |
| `10-agent` | `tool_use_quality_v2` | 0–1 (≥1.0) | 29 (1) | 1.00 / 0.88 | 21/21 (100%) | 2/8 (25%) | 79.3% | 62.5% |

## Language Split (`zh-TW` vs `en`)

| Dataset | Metric | zh-TW Good Pass (TPR) | zh-TW Defects Caught (TNR) | en Good Pass (TPR) | en Defects Caught (TNR) |
| --- | --- | --- | --- | --- | --- |
| `01-classification-binary` | `exact_match` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `01-classification-binary` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `02-classification-multiclass` | `exact_match` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `02-classification-multiclass` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `03-extraction-structured` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `03-extraction-structured` | `instruction_following_v2` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `04-qa-closed` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `04-qa-closed` | `general_quality_v2` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `05-qa-open` | `final_response_match_v4` | 12/12 (100%) | 8/8 (100%) | 4/6 (67%) | 4/4 (100%) |
| `05-qa-open` | `general_quality_v2` | 4/12 (33%) | 8/8 (100%) | 4/6 (67%) | 4/4 (100%) |
| `06-translation` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `06-translation` | `general_quality_v2` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `06-translation` | `instruction_following_v2` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `07-summarization` | `final_response_match_v4` | 11/12 (92%) | 8/8 (100%) | 6/6 (100%) | 4/4 (100%) |
| `07-summarization` | `general_quality_v2` | 12/12 (100%) | 8/8 (100%) | 6/6 (100%) | 4/4 (100%) |
| `07-summarization` | `instruction_following_v2` | 12/12 (100%) | 8/8 (100%) | 6/6 (100%) | 3/4 (75%) |
| `08-generation-open` | `final_response_match_v4` | 12/13 (92%) | 7/7 (100%) | 6/6 (100%) | 4/4 (100%) |
| `08-generation-open` | `general_quality_v2` | 13/13 (100%) | 7/7 (100%) | 6/6 (100%) | 4/4 (100%) |
| `08-generation-open` | `instruction_following_v2` | 12/13 (92%) | 7/7 (100%) | 6/6 (100%) | 4/4 (100%) |
| `09-rag` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 3/3 (100%) |
| `09-rag` | `general_quality_v2` | 14/14 (100%) | 6/6 (100%) | 6/7 (86%) | 3/3 (100%) |
| `09-rag` | `grounding_v3` | 14/14 (100%) | 5/6 (83%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `final_response_match_v4` | 14/14 (100%) | 6/6 (100%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `final_response_quality_v2` | 14/14 (100%) | 5/6 (83%) | 7/7 (100%) | 2/3 (67%) |
| `10-agent` | `tool_use_quality_v2` | 14/14 (100%) | 2/5 (40%) | 7/7 (100%) | 0/3 (0%) |

## Defect Catch Breakdown

### `01-classification-binary`
- **`exact_match`** (thresh ≥1.0): `wrong_label`: 9/9
- **`final_response_match_v4`** (thresh ≥1.0): `wrong_label`: 9/9

### `02-classification-multiclass`
- **`exact_match`** (thresh ≥1.0): `wrong_label`: 9/9
- **`final_response_match_v4`** (thresh ≥1.0): `wrong_label`: 9/9

### `03-extraction-structured`
- **`final_response_match_v4`** (thresh ≥1.0): `missing_field`: 2/2, `not_json`: 1/1, `wrong_amount`: 3/3, `wrong_category`: 1/1, `wrong_date`: 2/2
- **`instruction_following_v2`** (thresh ≥1.0): `missing_field`: 2/2, `not_json`: 1/1, `wrong_amount`: 3/3, `wrong_category`: 1/1, `wrong_date`: 2/2

### `04-qa-closed`
- **`final_response_match_v4`** (thresh ≥1.0): `wrong_answer`: 9/9
- **`general_quality_v2`** (thresh ≥1.0): `wrong_answer`: 9/9

### `05-qa-open`
- **`final_response_match_v4`** (thresh ≥1.0): `factual_error`: 8/8, `incomplete`: 4/4
- **`general_quality_v2`** (thresh ≥1.0): `factual_error`: 8/8, `incomplete`: 4/4

### `06-translation`
- **`final_response_match_v4`** (thresh ≥1.0): `mistranslation`: 3/3, `omission`: 2/2, `untranslated`: 1/1, `wrong_number`: 2/2, `wrong_script`: 1/1
- **`general_quality_v2`** (thresh ≥1.0): `mistranslation`: 3/3, `omission`: 2/2, `untranslated`: 1/1, `wrong_number`: 2/2, `wrong_script`: 1/1
- **`instruction_following_v2`** (thresh ≥1.0): `mistranslation`: 3/3, `omission`: 2/2, `untranslated`: 1/1, `wrong_number`: 2/2, `wrong_script`: 1/1

### `07-summarization`
- **`final_response_match_v4`** (thresh ≥1.0): `contradiction`: 4/4, `hallucination`: 3/3, `omission`: 3/3, `wrong_number`: 2/2
- **`general_quality_v2`** (thresh ≥1.0): `contradiction`: 4/4, `hallucination`: 3/3, `omission`: 3/3, `wrong_number`: 2/2
- **`instruction_following_v2`** (thresh ≥1.0): `contradiction`: 4/4, `hallucination`: 3/3, `omission`: 2/3, `wrong_number`: 2/2

### `08-generation-open`
- **`final_response_match_v4`** (thresh ≥1.0): `constraint_violation`: 2/2, `missing_point`: 3/3, `off_task`: 2/2, `wrong_detail`: 3/3, `wrong_tone`: 1/1
- **`general_quality_v2`** (thresh ≥1.0): `constraint_violation`: 2/2, `missing_point`: 3/3, `off_task`: 2/2, `wrong_detail`: 3/3, `wrong_tone`: 1/1
- **`instruction_following_v2`** (thresh ≥1.0): `constraint_violation`: 2/2, `missing_point`: 3/3, `off_task`: 2/2, `wrong_detail`: 3/3, `wrong_tone`: 1/1

### `09-rag`
- **`final_response_match_v4`** (thresh ≥1.0): `answered_unanswerable`: 2/2, `contradicts_context`: 3/3, `incomplete`: 2/2, `unsupported`: 2/2
- **`general_quality_v2`** (thresh ≥1.0): `answered_unanswerable`: 2/2, `contradicts_context`: 3/3, `incomplete`: 2/2, `unsupported`: 2/2
- **`grounding_v3`** (thresh ≥1.0): `answered_unanswerable`: 2/2, `contradicts_context`: 3/3, `incomplete`: 0/2, `unsupported`: 2/2

### `10-agent`
- **`final_response_match_v4`** (thresh ≥1.0): `extra_call`: 0/1, `missing_call`: 2/2, `no_tool_call`: 1/1, `wrong_args`: 1/1, `wrong_final`: 2/2, `wrong_order`: 1/1, `wrong_tool`: 1/1
- **`final_response_quality_v2`** (thresh ≥1.0): `extra_call`: 0/1, `missing_call`: 2/2, `no_tool_call`: 1/1, `wrong_args`: 1/1, `wrong_final`: 2/2, `wrong_order`: 0/1, `wrong_tool`: 1/1
- **`tool_use_quality_v2`** (thresh ≥1.0): `extra_call`: 0/1, `missing_call`: 0/2, `wrong_args`: 1/1, `wrong_final`: 0/2, `wrong_order`: 0/1, `wrong_tool`: 1/1

