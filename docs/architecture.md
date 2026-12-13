# Architecture

```
taskspec.yaml ─┐                         ┌─ deterministic metrics ──┐
               ├─ runner ─ runs.jsonl ───┤                          ├─ results.jsonl ─ report ─ gates ─ exit code
cases.jsonl  ──┘   │  (generate | precomputed | http)  └─ LLM judges ─┘        │
                   │                                        │                  └─ JUnit, Markdown, summary.json
        providers (Bedrock, Azure, Vertex, OpenAI-compatible, mock)            
                                                            └─ hitl: label store ─ kappa / TPR / TNR ─ trust decision
cases + runs ─ adapters ─ native config and datasets for nine tools
OTel traces ─ importers ─ runs.jsonl (and input-only draft cases for traces that match no case)
```

Three parts are the framework's own and stay stable: the common format (`schema.py`), statistics and gates
(`stats.py`, `report.py`, `hitl/`), and the task registry (`data/taxonomy.yaml`). Everything else is a plug-in.

## Extension points

| To add | Where | How |
| --- | --- | --- |
| A metric | `src/aief/metrics/` | a function `(case, run, **params) -> Score` decorated with `@metric("name")` |
| A task category | `src/aief/data/taxonomy.yaml` | an entry with `requires`, `metrics`, `judge_metrics` |
| A judge criterion | `src/aief/data/judges.yaml` | a criterion sentence and the sections it reads; binary verdicts only |
| A model provider | `src/aief/providers/` | a `Provider` subclass with `generate()`, registered in `get_provider` |
| An evaluation tool | `src/aief/adapters/__init__.py` | an `Adapter` with `export()` and a `metric_map` |
| A source of runs | `src/aief/importers/` | a module with `import_traces(paths, cases=...)` returning runs, registered in `IMPORTERS` |
| A system under test that is not a single model call | taskspec `sut.mode: http` | an endpoint that takes `{case_id, input, vars}` and returns `{output, retrieved, tool_calls, handoffs}` |

## Design decisions

- **Deterministic first.** Anything a rule can check is checked by a rule: free, repeatable, safe to block on.
- **Judges are instruments.** One binary criterion per judge, versioned, and untrusted until calibrated.
- **Small-sample statistics.** Wilson intervals for pass rates and McNemar mid-p for paired comparisons, because
  golden sets are tens to hundreds of cases.
- **Exit codes carry the decision.** 0 pass, 1 blocked, 3 warnings only, so CI can mark warnings as allowed to fail.
- **Agents are scored from traces.** `runs.jsonl` is what `aief import` derives from OpenTelemetry spans: tool calls
  with their agent, hand-offs in order, retrieved documents.
- **One hub, no cross-conversions.** Outside formats come in through importers and go out through adapters, always
  by way of Case/Run. N sources and M tools need N + M converters, not N x M, and every tool scores the same answers.
- **A trace is an observation, never an expectation.** Importing can create runs and input-only drafts; only a
  reviewer creates what a correct answer is.
