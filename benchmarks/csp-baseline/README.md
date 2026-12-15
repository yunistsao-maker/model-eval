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

Use the `byoi` file when you cannot load documents into a cloud knowledge base: it already carries the retrieved
passages and a response for every question, so nothing has to be ingested. Only the `prompts` form needs the 12 files
in `kb/` loaded into the retrieval system under test (a Bedrock Knowledge Base, an Azure AI Search index, a Vertex AI
Search data store). For the four unanswerable questions the reference answer is the refusal sentence the system
prompt asks for.

### Agent (`10-agent`)

| | AWS | Foundry | Google Cloud |
| --- | --- | --- | --- |
| Without responses | `aws/agentcore_dataset.json`: one AgentCore Evaluations dataset with 30 scenarios (`turns[].input`, `turns[].expected_response`, `expected_trajectory`, `assertions`) | `prompts.jsonl`: `query` (system and user messages), `ground_truth`, `tool_definitions`, `expected_actions` | `prompts.jsonl`: `prompt`, `reference`, `reference_trajectory` |
| With responses | `aws/byoi_sessions.jsonl`: per case, the `sessionSpans` and `evaluationReferenceInputs` of one AgentCore `Evaluate` call. Also `aws/final_answer_byoi.jsonl`: Bedrock model-evaluation format, final answers only | `byoi.jsonl`: adds `response` (assistant tool calls, tool results, final message), `tool_calls` and `actions` | `byoi.jsonl`: adds `response`, `intermediate_events`, `predicted_trajectory` |

The files with responses need no deployed agent and no tools: the tool calls and tool results are recorded in them.

**AWS.** AgentCore Evaluations scores OpenTelemetry spans of an agent session, so the controlled runs are stored as
spans. `tools/make_agentcore_sessions.py` replays each controlled run through a real Strands agent whose model is a
script, lets the Strands SDK emit the spans, and converts them with `convert_strands_to_adot` from the AgentCore
SDK: the call that SDK itself makes before sending in-memory spans to the Evaluate API. No model or cloud service
is involved. The spans therefore show a model id of `controlled-responses-v1`, zero token counts and millisecond
durations. One line of `byoi_sessions.jsonl` becomes one call per evaluator:

```python
import json, boto3

client = boto3.client("bedrock-agentcore", region_name="us-west-2")
for line in open("benchmarks/csp-baseline/datasets/10-agent/aws/byoi_sessions.jsonl", encoding="utf-8"):
    s = json.loads(line)
    for evaluator in ("Builtin.Correctness", "Builtin.TrajectoryExactOrderMatch", "Builtin.GoalSuccessRate"):
        out = client.evaluate(evaluatorId=evaluator, evaluationInput={"sessionSpans": s["sessionSpans"]},
                              evaluationReferenceInputs=s["evaluationReferenceInputs"])
        for r in out["evaluationResults"]:
            print(s["scenario_id"], evaluator, r.get("value"), r.get("label"), r.get("errorMessage"))
```

This loop has not been run against AWS. Each result carries an `ignoredReferenceInputFields` list, which shows the
reference fields that evaluator did not use.

**Foundry.** `actions` and `tool_calls` use the shapes in the SDK's own samples
([task navigation efficiency](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/ai/azure-ai-projects/samples/evaluations/agentic_evaluators/sample_task_navigation_efficiency.py),
[tool call accuracy](https://github.com/Azure/azure-sdk-for-python/blob/main/sdk/ai/azure-ai-projects/samples/evaluations/agentic_evaluators/sample_tool_call_accuracy.py)).
Map them with `{{item.actions}}`, `{{item.expected_actions}}`, `{{item.tool_calls}}` and `{{item.tool_definitions}}`.

**Google Cloud.** `gcp_agent_info.json` holds the agent description and tool declarations.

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
python benchmarks/csp-baseline/tools/make_agentcore_sessions.py     # only after changing the agent rows; needs strands-agents and bedrock-agentcore
pytest tests/test_csp_baseline.py
```

## What has and has not been checked

Checked without calling any service:

- Every file parses, has 30 records in the same order, and `aief validate` passes for all ten datasets.
- **Foundry.** `azure-ai-evaluation` 1.18 ran `evaluate()` with its F1 evaluator over all 30 lines of
  `04-qa-closed/azure/byoi.jsonl`. The agent columns match the official `azure-ai-projects` samples (read at commit
  `874a009`, 15 December 2026): `expected_actions` is a plain list of tool names in the dataset item, `actions` is a
  list of assistant messages with `tool_call` content, `tool_calls`, `tool_definitions`, `query`, `response` and
  `context` are item fields mapped with `{{item.<name>}}`. The agent-evaluators documentation page shows `actions`
  with `function_call` entries instead; these files follow the SDK sample. If the evaluator rejects `actions`, map
  `response` to it: it holds the same tool calls.
- **Google Cloud.** With `google-cloud-aiplatform` 2.12: the agent `byoi` file loads as an `EvaluationDataset`, the
  `intermediate_events` entries validate as `types.evals.Event`, `gcp_agent_info.json` validates as
  `types.evals.AgentInfo`. The SDK source states that `RubricMetric.GROUNDING` scores `response` against a `context`
  field and that scores collapse to 0 without one (the older `GROUNDEDNESS` read the prompt), and the SDK was traced
  carrying the `context` column of `09-rag/gcp/byoi.jsonl` into the request it builds.
- **AWS.** `agentcore_dataset.json` loads with `FileDatasetProvider` from `bedrock-agentcore` 1.30 as 30 predefined
  scenarios. All 30 lines of `byoi_sessions.jsonl` pass request validation for the `Evaluate` operation against the
  API model in `boto3` 1.44, with the reference inputs, and the spans come out of AWS's own serializer.

Not checked:

- **No file has been submitted to any of the three services.** Request validation proves the shape of a request, not
  that an evaluator produces a sensible score from it. Expect to adjust details on first use.
- How the AgentCore built-in evaluators treat spans from a scripted model (zero token counts, no latency).
- Whether Foundry's Task Navigation Efficiency accepts `actions` in the SDK-sample shape or the documentation-page
  shape. `expected_actions` is the same in both.
- The reference answers and the answer key were written and reviewed by one author and have not been reviewed by a
  second person. Treat disagreements between an evaluator and the key as worth a look in both directions.
- Google Cloud documents its dataset as a DataFrame with `prompt`, `response` and `reference` columns, or Gemini and
  OpenAI request files. The `gcp/*.jsonl` files here are that DataFrame, one row per line.
