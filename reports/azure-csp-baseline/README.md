# Microsoft Foundry (Azure) evaluation of benchmarks/csp-baseline

Open `report.html` in a browser (self-contained, no server needed). Same layout as the
[Bedrock](../bedrock-csp-baseline/) and [Google Cloud](../gcp-csp-baseline/) decks: title, method, summary, then
three slides per use case (results; evaluators and the judge's reasons; request/response with a case explorer).
Two slides are specific to this run: the effect of the pass threshold, and scores that were filled in after errors.

The deck only re-reads files that are already in the repository. Nothing is sent to Azure:

| Input | Contents |
| --- | --- |
| `benchmarks/csp-baseline/results/azure/raw/*.items.json` | the rows that were sent, with score, verdict and reason per evaluator |
| `benchmarks/csp-baseline/results/azure/raw/*.run.json` | run status, duration, error counts, token usage |
| `benchmarks/csp-baseline/datasets/*/answer_key.jsonl` | the right verdict, joined by case id |

```bash
python reports/azure-csp-baseline/build_report.py      # standard library only; reuses the Bedrock deck's styling
```

A case passes when Foundry says so: score ≥ the evaluator's default threshold (3 on the 1–5 scale, 1 on the 0/1
scale). The deck's numbers match `results/azure/report.md` on all 37 evaluator runs.

Notes:

- **Judge model:** `gpt-5.5-2026-04-24`.
- **Filled-in scores:** the run files record 71 evaluator errors in 28 cases (14 of them in `10-agent`), but the saved
  scores have a valid result for each. They were probably retried; the results folder does not say how, or which
  scores were filled in.
- **Responses scored:** the controlled responses only. No model generated answers in this run, so there is no
  model-quality figure.
- **Request:** the evaluation request and the script that sent it are not in the repository, so the deck shows the
  row that was sent instead.
