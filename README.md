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
