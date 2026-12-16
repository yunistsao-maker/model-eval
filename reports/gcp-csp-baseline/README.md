# Google Cloud evaluation of benchmarks/csp-baseline

Open `report.html` in a browser (self-contained, no server needed). Same layout as
[`../bedrock-csp-baseline/report.html`](../bedrock-csp-baseline/): title, method, summary, then three slides per use
case (results; metrics and the rubrics the judge wrote; request/response with a case explorer). Arrow keys move
between slides; ▸ sections and table rows expand.

The deck only re-reads files that are already in the repository. Nothing is sent to Google Cloud:

| Input | Written by |
| --- | --- |
| `benchmarks/csp-baseline/results/gcp/*.results.json` | `scripts/run_gcp_offline_eval.py` (scores, explanations, rubric verdicts, errors per case) |
| `benchmarks/csp-baseline/datasets/*/gcp/byoi.jsonl` | the rows that were sent, joined to the results by line number |
| `scripts/run_gcp_offline_eval.py` | the project, location, metric list and `evaluate()` call shown on the slides |

```bash
python reports/gcp-csp-baseline/build_report.py      # standard library only; reuses the Bedrock deck's styling
```

A case passes a metric when its score is 1.0, as in `results/gcp/report.md`. The deck's numbers match that report
on all 25 metric runs.

Notes:

- **Responses scored:** the controlled responses only (bring your own inference). No model generated answers in
  this run, so unlike the Bedrock deck there is no model-quality figure.
- **Judge model:** not set in the script and not recorded in the results, so it is the service default.
- **Judge prompts:** Google does not expose the prompts of its predefined metrics. The slides show what the service
  returns instead: the rubrics the judge wrote for each case, with a verdict and reasoning per rubric.
