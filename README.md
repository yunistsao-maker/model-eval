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
pytest -q                                              # 29 tests, offline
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

## Commands

| Command | Does |
| --- | --- |
| `aief init NAME --task translation [--scenario rag]` | scaffold `usecases/NAME/taskspec.yaml` and an example `cases.jsonl` |
| `aief validate TASKSPEC` | check every case carries the fields its task needs |
| `aief run TASKSPEC [--endpoint E] [--runs FILE] [--hitl DB]` | run, score, write `out/<id>/` (summary, results, runs, JUnit, Markdown) |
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
  the endpoint in the Playground or with `--endpoint` unless you want that. A taskspec that names an endpoint
  missing from the endpoints file makes the page fail to load (HTTP 500 from `/api/bootstrap`); endpoints added
  in the UI for one session do not count.
- **An empty label store gets sample data.** Unless `AIEF_NO_SAMPLE=1` is set, the first start runs the
  `qa-open-helpdesk` use case on mock endpoints and loads its verdicts with sample reviewer labels.
- **Case content leaves the machine.** Inputs, references and outputs are sent to the model endpoint and to the
  judge endpoint. Route confidential datasets only to endpoints and regions approved for them.

## Layout

```
src/aief/
  schema.py        Case / Run / Result
  data/            taxonomy.yaml, judges.yaml
  spec.py          TaskSpec and `aief init` scaffolding
  metrics/         deterministic, text overlap, retrieval, agent and multi-agent metrics
  judge.py         LLM-as-a-judge with regex-parsed binary verdicts
  providers/       bedrock, azure_openai / openai_compat, vertex, mock
  adapters/        exporters for nine evaluation tools
  hitl/            kappa, label store, review queue, trust decision
  runner.py report.py stats.py cli.py
  server/          FastAPI app and the single-page UI
usecases/          eleven worked examples: taskspec + golden dataset (+ sample runs)
examples/          plain SDK -> regex -> metrics script, and the same through aief
ci/gitlab-ci.yml   .github/workflows/eval.yml
```

## Notes

- All sample data is fictional. Mock outputs and mock judge verdicts are not evidence about any real system.
- Scores from different tools are not comparable even when the metric names match: each uses its own judge
  prompt and algorithm. Compare within one tool.
- No license file is included yet; choose one before publishing the repository.
