# ai-app-eval-framework

A framework of evaluation frameworks for LLM applications. A use-case team writes one `taskspec.yaml` and one
`cases.jsonl`. From those two files `aief`:

- scores models, prompts, skills, RAG systems, agents and multi-agent systems with deterministic metrics;
- runs LLM judges, and lets them block a merge only after humans have calibrated them (Cohen's kappa, TPR, TNR);
- exports the same cases and answers to nine evaluation tools, so each tool grades identical outputs;
- calls any Amazon Bedrock, Azure OpenAI / Microsoft Foundry, Google Cloud or OpenAI-compatible endpoint by name;
- serves a web UI for sending samples, browsing dataset formats, comparing tools and labelling judge verdicts.

Everything runs offline first, on a built-in mock endpoint, so you can try it without a cloud account.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                                              # offline
aief run usecases/binary-escalation/taskspec.yaml      # exit 0 pass, 1 blocked, 3 warnings only
aief serve                                             # UI at http://127.0.0.1:8000
```

To call a real model, edit `config/endpoints.yaml`, authenticate the way the cloud SDK expects, then:

```bash
pip install -e ".[aws]"                                # or [azure], [gcp]
aief run usecases/binary-escalation/taskspec.yaml --endpoint bedrock-haiku
```

API keys never go in a file or in the UI. An endpoint names the environment variable that holds the key
(`api_key_env`), or relies on the SDK credential chain (AWS role, Entra ID, Google ADC).

For a shared instance, CI and the static demo, see [Deployment](#deployment).

## Slides and a video walkthrough

[`docs/slides/`](docs/slides/) holds two slide decks in Traditional Chinese and a 2.5-minute screen recording of
the UI ([`ui-walkthrough.mp4`](docs/slides/ui-walkthrough.mp4)). They follow three examples, simple to complex,
from raw data to reading the metrics. GitHub plays the video in the browser; the decks need a clone, see
[`docs/slides/README.md`](docs/slides/README.md).

## The three-layer format

| Layer | File | Written by | Holds |
| --- | --- | --- | --- |
| Case | `cases.jsonl` | you | the input and what you expect: label, answer, required strings, gold document ids, expected tool calls, expected hand-offs |
| Run | `runs.jsonl` | the system under test | what it did: output, retrieved passages, tool calls, hand-offs, tokens, latency |
| Result | `results.jsonl` | a scorer | one score per case per metric, with a reason |

A case never contains what the system did, and a run never contains what was expected. That separation is what
lets many tools grade the same answers (bring your own inference).

## Task categories

A taskspec names a task category; the default metrics follow from it. Categories are defined by output shape
and by whether a reference exists, because that is what decides how an answer can be scored.

| Family | Task | Deterministic metrics | Judge metrics |
| --- | --- | --- | --- |
| A. Closed output | `classification.binary`, `classification.multiclass`, `classification.multilabel` | regex extract and match, accuracy, precision, recall, F1, MCC, confusion matrix | none |
| A. Closed output | `extraction.structured` | JSON validity, schema, field-level F1, extra fields | none |
| A. Closed output | `qa.closed` | required strings, exact match, token F1 | none |
| B. Open, with reference | `qa.open` | required strings, refusal correctness | correctness, completeness, relevance |
| B. Open, with reference | `translation` | chrF, BLEU, glossary adherence, placeholders, Traditional Chinese check, length ratio | adequacy, fluency |
| B. Open, with reference | `summarization` | length, compression, ROUGE-L | faithfulness, coverage |
| B. Open, with reference | `rewrite.transform` | forbidden terms, length ratio | meaning preserved, instruction following |
| C. Open, no reference | `generation.open` | forbidden terms, length | rubric, instruction following |
| C. Open, no reference | `code.generation` | parses, required strings | rubric |
| D. Scoring | `scoring.ranking` | absolute error, Spearman, weighted kappa | none |

Scenario packs add metrics on top: `rag` (hit@k, recall@k, MRR, nDCG, citation precision, refusal), `agent` (tool
selection, tool args, trajectory, step efficiency, forbidden tools), `multi_agent` (routing accuracy, hand-off order
and efficiency, loops) and `skill` (routing, plus lift measured with `aief compare`). Run `aief catalog tasks`,
`aief catalog metrics` or open the UI for the full list.

## From raw data to a golden dataset

Drop raw files into `inbox/<usecase>/` and run `aief ingest`. It writes **draft** cases; a dataset becomes golden
only when a person has reviewed the drafts and approved them.

```bash
mkdir -p inbox/my-faq && cp ~/Downloads/faq.xlsx inbox/my-faq/
aief ingest                                   # -> usecases/my-faq/cases.draft.jsonl, ingest_report.md, taskspec.yaml
# read usecases/my-faq/ingest_report.md, then fix or delete lines in cases.draft.jsonl
aief approve usecases/my-faq --all --reviewer your-name      # -> usecases/my-faq/cases.jsonl
aief validate usecases/my-faq/taskspec.yaml && aief run usecases/my-faq/taskspec.yaml
```

Try it with the samples: `aief ingest examples/raw/faq.csv --usecase my-faq`.

| Raw data | What `aief ingest` does | Model needed |
| --- | --- | --- |
| A table (csv, tsv, jsonl, json, xlsx) that holds the expectation: a label, an answer, a translation, a summary or expected JSON | Maps columns to case fields by header name and infers the task category. Deterministic. | no |
| A table with inputs only | Nothing by rule: a case needs an expectation. With `--endpoint`, a model drafts a reference answer for the reviewer to correct. | `--endpoint` |
| Documents (txt, md) | Splits them into passages (`docs.jsonl`). With `--endpoint`, a model drafts question and answer pairs per passage, each citing its passage as the gold document. | `--endpoint` |

What protects the result:

- **Drafts and golden cases are separate files.** `aief ingest` only ever writes `cases.draft.jsonl`. `aief run` and
  the gates read `cases.jsonl`, which only `aief approve` writes, with the reviewer's name and time on every case.
- **A model's draft must quote its evidence.** A drafted pair is discarded unless the evidence sentence it gives is
  found word for word in the passage. This removes invented answers; it does not prove a question is a good one.
- **Sensitive-looking content is held back.** Drafts containing an email address, phone number, Taiwan national ID,
  card number or API-key pattern are flagged and cannot be approved without `--allow-flagged`.
- **Nothing reviewed is overwritten.** Ids are derived from the input text, so re-running ingest adds only new rows,
  keeps hand-edited drafts, and never touches an approved case (`--refresh` regenerates drafts).

Recognised column headers (case-insensitive; set `columns:` in `inbox/<usecase>/ingest.yaml` for anything else):

| Case field | Headers |
| --- | --- |
| input | input, question, query, prompt, text, message, 問題, 提問, 輸入, 訊息, 內容, 工單 |
| answer | answer, expected, expected_answer, reference, ground_truth, 答案, 參考答案, 標準答案, 預期答案, 回覆 |
| label / labels | label, class, category, intent, 標籤, 類別, 分類, 意圖 / labels, 標籤集 |
| translation | source, original, 原文 with target, translation, 譯文, 翻譯 |
| summary / expected JSON | summary, 摘要 / json, expected_json, fields, 預期欄位 |
| extras | required, keywords, 關鍵字, 必要字串 · gold_doc_ids, doc_id, 文件編號 · rubric, 評分標準 · id, 編號 · language, difficulty, topic, tag_* become tags |

**Raw data in `inbox/` is committed with the repository.** In a public repository that publishes it. Use only data
you may publish, or work in a private copy. With `--endpoint`, the raw text is also sent to that model.

Automation: `.github/workflows/ingest.yml` runs `aief ingest` when a pull request adds files under `inbox/` and
commits the drafts to that branch, so the review happens in the pull request. Set the repository variable
`INGEST_ENDPOINT` and its key secret to enable model drafting. `ci/gitlab-ci.yml` has an `ingest` job that
publishes the drafts as a job artifact instead. Neither pipeline has been exercised on a hosted runner yet: try
each on a test branch first.

## From OpenTelemetry traces to runs

A trace records what the system did, so it becomes a **Run**: the answer, tool calls with the agent that made them,
hand-offs in order, retrieved documents, token usage. It never records what was expected, so the **Case** still
comes from the golden dataset. `aief import` converts the traces and works out which case each one answers.

```bash
aief import traces/ --cases usecases/multi-agent-triage/cases.jsonl          # -> out/otel/runs.jsonl, import_report.md
aief run usecases/multi-agent-triage/taskspec.yaml --runs out/otel/runs.jsonl --only-with-runs
```

Try it with the samples, which are real Strands Agents spans produced with a scripted model:
`aief import examples/otel --cases usecases/multi-agent-triage/cases.jsonl`.

| It reads | Details |
| --- | --- |
| Files | OTLP/JSON (`{"resourceSpans": ...}`, one document or one per line, as the Collector's file exporter writes), span JSON as the OpenTelemetry SDKs print it, and flat span records with attributes as a plain object; `.json`, `.jsonl`, `.ndjson`, or a folder of them |
| Content stored beside the spans | event records (`{"traceId", "spanId", "body": {"input": .., "output": ..}}` or OTLP `resourceLogs`), joined to their span by trace id and span id. This is how Bedrock AgentCore stores prompts and tool payloads when telemetry is split. Pass the span file and the record file together |
| CloudWatch Logs downloads | the `filter-log-events` / `get-log-events` wrapper (`{"events": [{"message": ...}]}`) and Logs Insights results (`@message`) around either kind of record |
| OpenTelemetry GenAI conventions | `gen_ai.operation.name` = `invoke_agent`, `execute_tool`, `retrieval`, `chat` and the other model calls; content on span attributes or on `gen_ai.client.inference.operation.details` events; `gen_ai.transfer.*` and `gen_ai.skill.name` |
| Older message events | `gen_ai.user.message`, `gen_ai.choice` and the like, which Strands Agents emits unless `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` is set |
| OpenInference | `openinference.span.kind`, `input.value`, `output.value`, `tool.name`, `retrieval.documents.N.document.*`, `llm.token_count.*` |
| LangChain and LangGraph extras | serialised LangChain messages inside input and output values, and `langgraph_checkpoint_ns`, which names the sub-graph a span ran in when the spans carry no agent name |

One trace becomes one run. How a trace finds its case, in this order:

1. **A span attribute**, `aief.case_id` by default (`--case-attr` names another). Set it when you replay golden cases
   through your system; in Strands that is `Agent(..., trace_attributes={"aief.case_id": case.id})`.
2. **Identical input text**, when `--cases` is given: the user's message in the trace equals exactly one case's `input`.
3. **Otherwise the trace is unmatched.** `--emit-cases FILE` writes an input-only draft case for it. A draft has no
   expectation: a reviewer adds what a correct answer must contain, then `aief approve`. Nothing a trace says is
   treated as the right answer.

Several traces for one case are scored as trials, in the order they happened.

What to know before trusting the result:

- **Content is opt-in.** Both conventions leave messages, tool arguments and documents off unless the
  instrumentation is told to record them (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`, or the option your
  instrumentation documents). A trace without content still gives tool names, hand-offs and usage, but no answer
  to grade; `import_report.md` counts those.
- **Hand-offs are not tool calls.** A tool span with `gen_ai.transfer.target.name`, a tool that wraps another
  agent's run, `handoff_to_agent` (Strands swarm), `transfer_to_agent` (ADK), any `transfer_to_*` tool (the usual
  LangGraph name) and a skill load are left out of `tool_calls` and show up in `handoffs` or `skills_loaded`. Name
  other transfer tools with `--handoff-tool NAME` (`*` is a wildcard), or keep them all with `--keep-control-tools`.
- **A graph or workflow reported as an agent is not a hand-off.** An agent span that only wraps other agents and
  makes no model or tool call of its own is left out of `handoffs`. Traces that only create an agent are skipped.
- **The final answer** is the root span's, else that of the agent that finished last, else the last model call. The
  report says when it had to fall back.
- **Verified against real spans** from each of these, run offline with a scripted model (the traces and the
  scripts that made them are in `tests/fixtures/otel/`):

  | Framework | Instrumentation | Result |
  | --- | --- | --- |
  | Strands Agents 1.69 | built in, default and `gen_ai_latest_experimental` | agents as tools, swarm, failing tool |
  | Google ADK 2.16 | built in | content needs `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` and `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`; without them only the trajectory comes through |
  | LangGraph 1.3 | OpenInference (`openinference-instrumentation-langchain` 0.1.93) | agent names come from the graph, not from span attributes |
  | LangGraph 1.3 | OpenLLMetry (`opentelemetry-instrumentation-langchain` 0.64) | works; agent spans sit beside the work, not around it |
  | Bedrock AgentCore | Strands behind `BedrockAgentCoreApp` (SDK 1.30), then Strands, LangGraph and ADK spans after the AWS distro's content split (`aws-opentelemetry-distro` 0.24) | spans plus event records give the same run as unsplit spans |

  All twelve variants give the same hand-offs and the same tool calls with their arguments and results.
- **Not verified:** spans downloaded from a deployed AgentCore runtime. The split was run locally with the
  distro's own code, and the CloudWatch record layout follows the AWS documentation; neither has been compared
  with an export from an AWS account. The OpenAI Agents SDK, CrewAI and AutoGen have not been tried. The GenAI
  conventions are still marked Development and these instrumentations change often: after an upgrade, import one
  trace and read `import_report.md` before relying on it.
- **Traces are production data.** `out/` is git-ignored; keep `runs.jsonl` and draft cases made from traces out of a
  public repository.

## Commands

| Command | Does |
| --- | --- |
| `aief init NAME --task translation [--scenario rag]` | scaffold `usecases/NAME/taskspec.yaml` and an example `cases.jsonl` |
| `aief ingest [PATH] [--usecase N] [--endpoint E]` | turn raw files in `inbox/` (or one file) into draft cases |
| `aief approve USECASE_DIR --all \| --ids a,b --reviewer NAME` | promote reviewed drafts to `cases.jsonl`, the golden dataset |
| `aief validate TASKSPEC` | check every case carries the fields its task needs |
| `aief import PATH... [--cases FILE] [--emit-cases FILE] [--case-attr KEY] [--handoff-tool NAME]` | turn OpenTelemetry traces into `runs.jsonl` |
| `aief run TASKSPEC [--endpoint E] [--runs FILE] [--cases FILE] [--only-with-runs] [--hitl DB]` | run, score, write `out/<id>/` (summary, results, runs, JUnit, Markdown) |
| `aief export TASKSPEC --to promptfoo,bedrock [--runs FILE]` | write native config and dataset for other tools |
| `aief compare BASE CAND --metric M` | paired comparison with McNemar mid-p: model A vs B, with skill vs without, multi-agent vs single agent |
| `aief calibrate [--metric M]` | kappa, TPR, TNR of each judge against human labels, and whether it may block |
| `aief serve` | the web UI |

## Framework adapters

`aief export` writes files for: promptfoo, DeepEval, Ragas, MLflow 3, Strands Agents Evals, Google ADK eval,
Amazon Bedrock Evaluations (BYOI), Microsoft Foundry (local SDK and cloud Evals API) and Google Cloud Gen AI evals.
Adding a tool is one adapter in `src/aief/adapters/__init__.py`.

What has been verified:

- The promptfoo export was run with promptfoo 0.127.0 on four use cases. Its deterministic assertions
  (required strings, exact match, regex extraction, JSON, tool selection, trajectory order) gave the same verdict
  as `aief` on all 70 compared (case, metric) pairs.
- The scripts for the other eight tools follow each vendor's documented API and compile, but they were not
  executed against the live services here. Pin package versions and run each once in your account before
  putting it in CI. LLM-graded assertions were not run either: they need a judge endpoint.

## Three-cloud evaluation baseline

[`benchmarks/csp-baseline/`](benchmarks/csp-baseline/) holds ten datasets of 30 cases each (eight task categories,
RAG and agent; 20 Traditional Chinese and 10 English cases per dataset), stored in the common format and in the
input formats of Amazon Bedrock Evaluations, Microsoft Foundry and the Google Cloud Gen AI evaluation service. Each
comes with hand-written responses that carry known defects and an answer key, so the three services can be compared
on identical inputs. See its [README](benchmarks/csp-baseline/README.md).

## Human-in-the-loop judge calibration

LLM judges are lenient: they tend to pass answers a human would reject, and raw agreement hides that. So:

1. `aief run ... --hitl out/hitl.sqlite` queues every judge verdict.
2. Reviewers label a blind, balanced sample in the UI (the verdict is hidden until they answer).
3. `aief calibrate` reports kappa, TPR and TNR with the human consensus as truth.
4. A gate on a judge metric is enforced only when kappa >= 0.60, TNR >= 0.70, TPR >= 0.80 and there are at
   least 30 labelled items with 10 in each class. Until then the gate is reported as a warning.
5. Disagreements are the material for fixing the judge prompt. Bump the judge `version` in
   `src/aief/data/judges.yaml`, re-grade the same frozen items, and check again.

Thresholds are options of `aief calibrate` and fields in the UI.

## Deployment

There are three ways to run it: on your own machine, as a shared instance for a team, and as a CI pipeline with
no server at all. Start every command from the repository root: the CLI and the server read `usecases/` and
`config/endpoints.yaml` relative to the working directory unless the [settings](#settings) say otherwise.

### 1. Local workstation

1. Install the package with the server and the cloud SDK you need.

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install ".[server,aws]"          # extras: aws (boto3), azure (azure-identity), gcp (google-genai)
   ```

2. Authenticate the way each cloud SDK expects. Nothing is stored by this project.

   | Cloud | How | Needs |
   | --- | --- | --- |
   | AWS | any boto3 credential source: `aws sso login`, a profile, or a role | `bedrock:InvokeModel` on the model or inference profile, and on the foundation models the profile routes to |
   | Azure | `export AZURE_OPENAI_API_KEY=...`, or set `auth: entra` on the endpoint and run `az login` | access to the deployment named in `model` |
   | Google Cloud | `gcloud auth application-default login` | the project set in `project`, with the model enabled |
| Anthropic API | `export ANTHROPIC_API_KEY=...` in the shell that starts `aief`; no extra to install | the `claude-haiku` and `claude-sonnet` endpoints; check the model ids against your account |

3. Edit `config/endpoints.yaml`. Confirm each model id, deployment name, base URL and project in your own account;
   the shipped values are examples.

4. Check one endpoint from the command line before opening the UI.

   ```bash
   aief run usecases/binary-escalation/taskspec.yaml --endpoint bedrock-haiku --limit 3
   ```

5. Start the UI and pick the endpoint in the Playground.

   ```bash
   aief serve                           # http://127.0.0.1:8000
   ```

### 2. Shared instance for a team

The server is a single FastAPI process. Run it in a container behind your own sign-in.

1. Add a `Dockerfile` at the repository root. The image is not built in CI yet, so build and run it once yourself
   before relying on it.

   ```dockerfile
   FROM python:3.12-slim
   WORKDIR /app
   COPY . .
   RUN pip install --no-cache-dir ".[server,aws]"
   ENV AIEF_HITL_DB=/data/hitl.sqlite AIEF_NO_SAMPLE=1
   EXPOSE 8000
   CMD ["aief", "serve", "--host", "0.0.0.0", "--port", "8000"]
   ```

2. Build and run it with a volume for the label store.

   ```bash
   docker build -t aief .
   docker run -d --name aief -p 127.0.0.1:8000:8000 -v aief-data:/data aief
   ```

3. Give the container cloud access through its platform identity (an IAM task or instance role, a managed
   identity, a workload identity), not through keys baked into the image. For an endpoint that needs a key, inject
   the variable named in `api_key_env` from your secret store.

4. Put authentication and TLS in front of it: an internal SSO reverse proxy, or a load balancer with OIDC. Use `/`
   as the health check path.

5. Keep it to one replica. Human labels are stored in SQLite on the `/data` volume; several replicas would each
   see a different file, and without the volume the labels are lost on every redeploy.

### 3. CI pipeline, no server

- **GitLab**: copy `ci/gitlab-ci.yml` to `.gitlab-ci.yml`. Each use case job validates the dataset, runs it, writes
  JUnit results for the merge request and exports to the frameworks named in the taskspec. Exit code 3 (only
  warn-level gates failed) is marked as allowed to fail.
  - Set `EVAL_ENDPOINT` to a real endpoint name; the default is `mock`.
  - Authenticate the runner with GitLab OIDC to a cloud role, not with static keys.
  - Point `HITL_DB` at storage that survives between jobs. Judge gates are enforced only when the label store
    shows the judge is calibrated, so an empty store means judges never block.
- **GitHub**: `.github/workflows/eval.yml` already runs the tests and one use case on the mock endpoint for every
  push and pull request. Add a cloud login step and `--endpoint` to gate on a real model.

### Static demo

```bash
python scripts/build_demo.py           # writes dist/index.html and dist/bundle.json
python -m http.server 8080 --directory dist
```

The two files can be hosted on any static web server. The demo shows stored mock results only: it cannot call a
model, and labels entered there stay in the visitor's browser.

### Updating an existing install

The steps are the same for every later version. Run them in the folder you cloned, with the server stopped.

1. Pull. `git status --short` first shows your own edits, usually `config/endpoints.yaml`.

   ```bash
   git status --short
   git pull
   ```

   If git refuses because `config/endpoints.yaml` has local changes, set yours aside, pull, and put them back:

   ```bash
   git stash
   git pull
   git stash pop                        # on a conflict, edit the file and keep the endpoints you need
   ```

   To avoid this next time, keep your endpoints in a copy that git ignores or that lives outside the repository,
   and name it in `AIEF_ENDPOINTS`.

2. Reinstall into the same virtual environment. A plain `pip install .` copies the code, so the old version keeps
   running until you do. An editable install (`pip install -e .`) follows the folder, and needs repeating only
   when `pyproject.toml` changes.

   ```bash
   source .venv/bin/activate
   pip install ".[server,aws]"          # the same extras as the first time
   ```

3. Export the API key variables again if this is a new shell, then start the server and reload the page.

   ```bash
   aief serve
   ```

Nothing under `out/` is touched: the label store `out/hitl.sqlite` keeps every human label. Your own folders in
`usecases/` and `inbox/` stay as they are. For a container, rebuild the image from the new checkout and start it
on the same volume.

### Settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `AIEF_ENDPOINTS` | `config/endpoints.yaml` | endpoint definitions, for the CLI and the server |
| `AIEF_USECASES` | `usecases` | folder of use cases the UI loads |
| `AIEF_HITL_DB` | `out/hitl.sqlite` | label store the UI reads and writes (the CLI takes `--hitl` and `--db`) |
| `AIEF_NO_SAMPLE` | unset | set to `1` so an empty label store is not filled with the sample review set |
| `aief serve --host --port` | `127.0.0.1`, `8000` | bind address; keep the default unless a proxy sits in front |

### Before you expose it

- **There is no login.** Anyone who can reach the server can call your model endpoints with the server's
  credentials and read every case and label. Never bind it to a public address.
- **Loading the UI runs every use case once.** To fill its screens, the server runs each use case against the
  endpoint and judges named in that use case's own taskspec, the first time the page is opened after a start. The
  shipped taskspecs use the mock endpoints, so this costs nothing. If you point a taskspec at a real model, every
  restart followed by a page load calls it for all of that use case's cases. Leave taskspecs on `mock` and choose
  the endpoint in the Playground or with `--endpoint` unless you want that. A use case that cannot be loaded
  (a taskspec naming an endpoint missing from the endpoints file, or drafts not yet approved) is skipped and
  listed in a banner at the top of the page; endpoints added in the UI for one session do not count.
- **An empty label store gets sample data.** Unless `AIEF_NO_SAMPLE=1` is set, the first start runs the
  `qa-open-helpdesk` use case on mock endpoints and loads its verdicts with sample reviewer labels.
- **Case content leaves the machine.** Inputs, references and outputs are sent to the model endpoint and to the
  judge endpoint. Route confidential datasets only to endpoints and regions approved for them.

## Layout

```
docs/slides/       two slide decks, the UI walkthrough video, build.py
src/aief/
  schema.py        Case / Run / Result
  data/            taxonomy.yaml, judges.yaml
  spec.py          TaskSpec and `aief init` scaffolding
  metrics/         deterministic, text overlap, retrieval, agent and multi-agent metrics
  judge.py         LLM-as-a-judge with regex-parsed binary verdicts
  providers/       bedrock, azure_openai / openai_compat, vertex, mock
  adapters/        exporters for nine evaluation tools
  importers/       OpenTelemetry traces -> runs
  hitl/            kappa, label store, review queue, trust decision
  ingest.py        raw files -> draft cases -> approved golden dataset
  runner.py report.py stats.py cli.py
  server/          FastAPI app and the single-page UI
usecases/          eleven worked examples: taskspec + golden dataset (+ sample runs)
inbox/             drop raw data here, one folder per use case
examples/          plain SDK -> regex -> metrics script, the same through aief, raw/ sample files, otel/ sample traces
ci/gitlab-ci.yml   .github/workflows/eval.yml
benchmarks/        csp-baseline: ten datasets in the three clouds' input formats, with an answer key
```

## Notes

- All sample data is fictional. Mock outputs and mock judge verdicts are not evidence about any real system.
- Scores from different tools are not comparable even when the metric names match: each uses its own judge
  prompt and algorithm. Compare within one tool.
- No license file is included yet; choose one before publishing the repository.
