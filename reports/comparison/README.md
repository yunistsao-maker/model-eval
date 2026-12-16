# Amazon Bedrock vs Google Cloud: evaluator comparison

`report.html` is a single-file interactive slide deck (open it in a browser; arrow keys to navigate).
It compares how well each cloud's evaluators reproduce the answer key of `benchmarks/csp-baseline`
on the **controlled responses** (`byoi.jsonl`, the same hand-written responses for both clouds).

- Title, then a **summary** slide: best evaluator per cloud per use case (click a row to jump).
- Per use case, three slides: scoreboard (agreement, defects caught, good responses rejected, defects by type,
  findings), case by case (verdict grid, red where an evaluator disagrees with the key, click a case for
  prompt, reference, response and each evaluator's explanation), and how each cloud was called (request and response).

## Inputs

| Cloud | Files | Evaluators |
|---|---|---|
| Bedrock | `reports/bedrock-csp-baseline/results/<ds>.ctl.json` | Model Evaluation jobs, judge Claude Sonnet 4.6: built-in metrics + custom `csp_verdict` |
| Bedrock | `reports/bedrock-csp-baseline/results/gpt55/<ds>.ctl.json` | same `csp_verdict` prompt judged by GPT 5.5 via the Converse API (evaluation jobs with a GPT 5.5 evaluator fail in this account, see that folder's README) |
| Bedrock | `reports/bedrock-csp-baseline/results/10-agent.agentcore.json` | AgentCore Evaluate (10-agent only) |
| Google Cloud | `benchmarks/csp-baseline/results/gcp/<ds>.results.json` | Gen AI evaluation service, predefined metrics, service-default judge |

Pass rules: Bedrock uses the thresholds of the Bedrock deck (`csp_verdict` = 1, Correctness = 1, Completeness ≥ 0.75, …;
Refusal is left out because it is not a pass/fail metric). Google Cloud passes at score = 1.0.

## Rebuild

```bash
python reports/comparison/build_report.py            # all datasets
python reports/comparison/build_report.py --only 05-qa-open   # one dataset (design preview)
```

No cloud calls: the builder only reads the saved results.
