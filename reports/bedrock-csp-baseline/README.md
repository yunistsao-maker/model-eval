# Amazon Bedrock evaluation of benchmarks/csp-baseline

Open `report.html` in a browser (self-contained, no server needed). Arrow keys move between slides; the
dropdown jumps to a use case; ▸ sections and table rows expand.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `submit.py` | Uploads each dataset to `s3://$BEDROCK_EVAL_BUCKET/csp-baseline/input/` and calls `CreateEvaluationJob`. Two jobs per dataset: `ctl` scores the controlled responses (`aws/byoi.jsonl`), `gen` has Bedrock call Claude Sonnet 5.5 on `aws/prompts.jsonl`. Requests and responses go to `jobs.json`. |
| 2 | `agentcore.py` | Sends the 30 recorded agent sessions of `10-agent` to the AgentCore `Evaluate` API (4 evaluators). |
| 3 | `collect.py` | Downloads the job outputs, joins them to `answer_key.jsonl`, writes `results/*.json`. |
| 4 | `build_report.py` | Renders `report.html` from `results/` (and `results/gpt55/` for the second judge). |
| – | `judge_converse.py` | Second judge, GPT 5.5: scores the controlled responses with the same `csp_verdict` prompt through the Converse API, writes `results/gpt55/`. |

```bash
export BEDROCK_EVAL_BUCKET=<your-bucket>                                    # in us-east-1
export BEDROCK_EVAL_ROLE_ARN=arn:aws:iam::<ACCOUNT_ID>:role/<evaluation-role>   # trusted by bedrock.amazonaws.com, S3 read/write, bedrock:InvokeModel
python -m venv .venv && .venv/bin/pip install boto3
.venv/bin/python submit.py            # --only 05,08 --kind gen to rerun a subset
.venv/bin/python agentcore.py
.venv/bin/python collect.py           # rerun until every job shows Completed
.venv/bin/python build_report.py
```

Setup used for the run on 2026-12-16 (us-east-1):

- Generator: `us.anthropic.claude-sonnet-5-5`.
- Judge: `us.anthropic.claude-sonnet-4-6`. Bedrock rejected `claude-sonnet-5-5` and `claude-sonnet-5` as evaluator models.
- Task type `General`: the only one Bedrock accepts for LLM-as-a-judge jobs.
- `09-rag` controlled run: `referenceContexts` removed before upload, because Bedrock rejects a dataset in which only some rows carry it.
- `10-agent`: no Sonnet run (needs a live agent with tools); final answers via Model Evaluation, trajectories via AgentCore.

The AWS account ID in `jobs.json`, `results/` and `report.html` is replaced with `<ACCOUNT_ID>`. To download
outputs again with `collect.py`, use a `jobs.json` that has the real job ARNs.

GPT 5.5 as a second judge: Bedrock evaluation jobs do not accept it in this account. With `openai.gpt-5.5` the job
is accepted, then fails with "You don't have access to the specified evaluator model". The inference profile
`us.openai.gpt-5.5` is rejected as an invalid evaluator id. Adding AWS Marketplace permissions to the role did not
change that. `judge_converse.py` therefore sends the identical `csp_verdict` prompt to `us.openai.gpt-5.5` through
the Converse API: 300 calls, controlled responses only, no built-in metrics. Select the judge with the switch at the
bottom of the deck.

```bash
.venv/bin/python judge_converse.py --model us.openai.gpt-5.5 --tag gpt55
```
