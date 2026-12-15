# Three-cloud evaluation baseline

Ten small datasets for comparing the managed evaluation services of AWS, Microsoft and Google Cloud on the same
inputs. Each dataset has 30 cases with reference answers: lines 1-20 are Traditional Chinese (Taiwan), lines
21-30 are English. Every dataset is stored in this repository's common format and in the input format each cloud
asks for, in two forms:

- **prompts**: the prompt and the reference answer. The cloud service calls a model and scores what it returns.
- **byoi** (bring your own inference): the same rows plus a response. The service only scores.

The `byoi` files carry *controlled responses*: answers written by hand for this benchmark, about a third of them
with one deliberate defect. `answer_key.jsonl` says which. Because all three services score identical responses
and the right verdict is known, differences between their results are differences between the evaluators, not
between models. **The controlled responses were not produced by any model** and say nothing about model quality.

All companies, people, ticket numbers and policies in the data are invented.

## Datasets

| Folder | Task | Cases | Controlled responses with a defect | Defect types |
| --- | --- | --- | --- | --- |
| `01-classification-binary` | Does a customer message need a human? (`yes` / `no`, rules stated in the prompt) | 30 | 9 | wrong label |
| `02-classification-multiclass` | Route an internal request to one of six teams | 30 | 9 | wrong label |
| `03-extraction-structured` | Expense text to a JSON object with five fields | 30 | 9 | wrong amount, wrong date, missing field, wrong category, not JSON |
| `04-qa-closed` | Short factual answers about IT basics | 30 | 9 | wrong answer |
| `05-qa-open` | Two- or three-sentence explanations | 30 | 12 | factual error, incomplete |
| `06-translation` | English to Traditional Chinese (20), Traditional Chinese to English (10) | 30 | 9 | mistranslation, omission, wrong number, Simplified Chinese, left untranslated |
| `07-summarization` | One-sentence summaries of notices and reports | 30 | 12 | hallucination, contradiction, omission, wrong number |
| `08-generation-open` | Short workplace writing with stated constraints | 30 | 11 | missing point, wrong detail, constraint violation, off task, wrong tone |
| `09-rag` | Questions over the 12 documents in `kb/`; four have no answer there | 30 | 9 | contradicts the context, unsupported claim, incomplete, answers an unanswerable question |
| `10-agent` | IT service desk assistant with the six tools in `tools.json` | 30 | 9 | wrong tool, wrong arguments, missing call, extra call, wrong order, no tool call, final answer contradicts the tool result |

## Files in each dataset

```
cases.jsonl               expectations in the common format (input, reference, tags.lang)
runs.controlled.jsonl     the controlled responses in the common format (RAG: retrieved passages; agent: tool calls and results)
answer_key.jsonl          id, line number, lang, expected_verdict (pass / fail), defect
taskspec.yaml             lets `aief run` score the same files locally
aws/    prompts.jsonl  byoi.jsonl
azure/  prompts.jsonl  byoi.jsonl
gcp/    prompts.jsonl  byoi.jsonl
```

Line *n* of every file in a dataset is the same case, so results join to `answer_key.jsonl` by line number where a
format has no id column. `10-agent/aws/` differs: see [Agent](#agent-10-agent).

## Field mapping

| | Amazon Bedrock Evaluations | Microsoft Foundry evaluations | Google Cloud Gen AI evaluation service |
| --- | --- | --- | --- |
| Prompt | `prompt` | `query` | `prompt` |
| Reference answer | `referenceResponse` | `ground_truth` | `reference` |
| Response to score | `modelResponses[0].response` + `modelIdentifier` | `response` | `response` |
| Slice | `category` (`zh-TW` or `en`) | `category` | none: split by line number |
| Source text (translation, summarization) | inside `prompt` | inside `query`, and `context` in `byoi` | inside `prompt` |
| File | JSON Lines, uploaded to S3 | JSON Lines, uploaded as a dataset | JSON Lines, read with `pandas.read_json(..., lines=True)` |

Formats follow the vendors' documentation as read in December 2026:
[Bedrock model evaluation datasets](https://docs.aws.amazon.com/bedrock/latest/userguide/model-evaluation-prompt-datasets-judge.html),
[Bedrock RAG evaluation datasets](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-evaluation-prompt-retrieve-generate.html),
[AgentCore dataset schema](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/dataset-evaluations-schema.html),
[Foundry evaluation dataset schema](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/evaluation-dataset-schema),
[Foundry agent evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/agent-evaluators),
[Google Cloud evaluation dataset](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/evaluation-dataset),
[Google Cloud agent evaluation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/evaluation-agents).

### RAG (`09-rag`)

| | Bedrock (RAG evaluation, retrieve and generate) | Foundry | Google Cloud |
| --- | --- | --- | --- |
| Question | `conversationTurns[0].prompt.content[0].text` | `query` | `prompts`: `prompt`. `byoi`: `question`, and `prompt` holds the instruction, the passages and the question |
| Reference answer | `referenceResponses` | `ground_truth` | `reference` |
| Retrieved passages | `output.retrievedPassages.retrievalResults[]` (`name` = document id) | `context` (passages joined) | `context` |
| Expected passages | `referenceContexts` (omitted for the four unanswerable questions) | not carried | not carried |
| Response | `output.text`, with `knowledgeBaseIdentifier` = `csp-baseline-kb` | `response` | `response` |

For the `prompts` form the service has to retrieve by itself, so load the 12 files in `kb/` into the retrieval system
under test first (a Bedrock Knowledge Base, an Azure AI Search index, a Vertex AI Search data store). For the four
unanswerable questions the reference answer is the refusal sentence the system prompt asks for.

### Agent (`10-agent`)

| | AWS | Foundry | Google Cloud |
| --- | --- | --- | --- |
| Without responses | `aws/agentcore_dataset.json`: one AgentCore Evaluations dataset with 30 scenarios (`turns[].input`, `turns[].expected_response`, `expected_trajectory`, `assertions`) | `prompts.jsonl`: `query` (system and user messages), `ground_truth`, `tool_definitions`, `expected_actions` | `prompts.jsonl`: `prompt`, `reference`, `reference_trajectory` |
| With responses | `aws/final_answer_byoi.jsonl`: Bedrock model-evaluation format, **final answers only** | `byoi.jsonl`: adds `response` (assistant tool calls, tool results, final message) and `actions` | `byoi.jsonl`: adds `response`, `intermediate_events`, `predicted_trajectory` |

AgentCore Evaluations scores OpenTelemetry traces of a running agent, not a file of responses, so there is no AWS
file that carries the controlled tool calls. To use the AWS agent dataset, deploy an agent with the six tools in
`tools.json` (return the results recorded in `runs.controlled.jsonl` so answers are reproducible) and let AgentCore
invoke it. `gcp_agent_info.json` holds the agent description and tool declarations for Google Cloud.

## How to use the answer key

1. Run each service on the `byoi` file of a dataset with the evaluators you want to compare (correctness against
   the reference, faithfulness or groundedness for RAG, tool-use evaluators for the agent).
2. Turn each service's score into pass or fail with that service's own threshold. The services use different scales,
   so compare verdicts, not raw scores.
3. Join to `answer_key.jsonl` and count, per service and per language: defects caught (true negatives), defects
   missed, and good responses rejected. With 30 cases per dataset the numbers are coarse: a difference of one or two
   cases between services is within noise, so pool datasets or add cases before drawing conclusions.

`defect` tells you which kind of error an evaluator misses. Some defects are only visible to an evaluator that looks
at the right thing: `wrong_order` and `extra_call` need a trajectory metric, `unsupported` needs a groundedness
metric, `wrong_script` (Simplified Chinese) needs a judge that knows the target is Traditional Chinese.

## Scoring locally, and using real model outputs

```bash
D=benchmarks/csp-baseline/datasets/04-qa-closed
aief run $D/taskspec.yaml --runs $D/runs.controlled.jsonl --no-judges     # score the controlled responses
aief run $D/taskspec.yaml --endpoint claude-haiku --out out/qa-closed      # ask a real model instead
python benchmarks/csp-baseline/build.py --runs out/qa-closed/runs.jsonl --dataset 04-qa-closed --name claude-haiku
```

The last command writes `byoi.claude-haiku.jsonl` next to each `byoi.jsonl`, so the three services can score a real
model's answers on the same cases. It covers the eight model tasks; RAG and agent runs come from your own system.
There is no answer key for real outputs.

On the controlled responses, this repository's deterministic metrics agree with the answer key on all 30 cases for
datasets 01 to 04 and 10, and on 29 of 30 for 09 (the miss is an unsupported extra claim, which needs a judge).
Datasets 05 to 08 need a judge: overlap scores such as ROUGE-L and chrF do not separate good from defective
responses there. That is the part the cloud evaluators are being compared on.

To browse the datasets in the UI: `AIEF_USECASES=benchmarks/csp-baseline/datasets aief serve`.

## Rebuilding

The rows live in `source/*.py`. After editing them:

```bash
python benchmarks/csp-baseline/build.py     # rewrites datasets/, kb/, tools.json, gcp_agent_info.json
pytest tests/test_csp_baseline.py
```

## What has and has not been checked

- Checked: every file parses, has 30 records in the same order, and `aief validate` passes for all ten datasets.
  The files were generated from the documented field names; the Bedrock RAG, AgentCore and Foundry rows follow the
  examples on the pages linked above.
- Checked offline against the vendors' Python packages, without calling any service: `azure-ai-evaluation` 1.18
  ran `evaluate()` with its F1 evaluator over all 30 lines of `04-qa-closed/azure/byoi.jsonl`; with
  `google-cloud-aiplatform` 2.12 the agent `byoi` file loads as an `EvaluationDataset`, the `intermediate_events`
  entries validate as `types.evals.Event`, and `gcp_agent_info.json` validates as `types.evals.AgentInfo`.
- **Not checked: no file has been submitted to any of the three services.** Expect to adjust details on first use.
  The least certain parts are whether Foundry's Task Navigation Efficiency evaluator reads `expected_actions` from a
  dataset column as a plain list of tool names (it is not in the local package), whether Google Cloud's grounding
  metric reads the `context` column or only the passages inside `prompt` (the RAG `byoi` file provides both), and
  the AgentCore dataset, which was written from the schema page alone.
- The reference answers and the answer key were written and reviewed by one author and have not been reviewed by a
  second person. Treat disagreements between an evaluator and the key as worth a look in both directions.
- Google Cloud documents its dataset as a DataFrame with `prompt`, `response` and `reference` columns, or Gemini and
  OpenAI request files. The `gcp/*.jsonl` files here are that DataFrame, one row per line.
