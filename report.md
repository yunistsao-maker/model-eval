# Bedrock model comparison: Claude Haiku 4.5 vs GPT-5.5 vs Claude Opus 5.5

Run on 2026-12-14 against Amazon Bedrock in `us-east-1`, using `aief` from this repository. The same answers were
then re-graded by Gemini on Google Cloud as a second, non-Claude judge (partly complete, see below). The datasets
are the fictional sample use cases shipped in `usecases/`; these results say nothing about any real system.

## Bottom line

None of the differences between the three models is statistically significant on these datasets (every McNemar
mid-p is above 0.1). Haiku 4.5 is the fastest and produces the fewest tokens, so it is the sensible default until a
larger or more discriminating dataset shows otherwise.

## Setup

| Endpoint | Bedrock model id | Settings |
| --- | --- | --- |
| `bedrock-haiku` | `us.anthropic.claude-haiku-4-5-20251001-v1:0` | temperature 0, max_tokens 1024 |
| `bedrock-gpt-5-5` | `us.openai.gpt-5.5` | temperature omitted, max_tokens 4096 |
| `bedrock-opus-5-5` | `us.anthropic.claude-opus-5-5` | temperature omitted, max_tokens 4096 |

- **binary-escalation**: 12 cases, `classification.binary`, deterministic metrics only.
- **qa-open-helpdesk**: 36 cases, `qa.open`, deterministic metrics plus two LLM judges. All three models were graded
  by the same judge, `bedrock-sonnet-judge` (`us.anthropic.claude-sonnet-4-6`), via `taskspec.bedrock.yaml`.
- One trial per case. The judges are **not calibrated** against human labels yet.

## Results

| | Haiku 4.5 | GPT-5.5 | Opus 5.5 |
| --- | --- | --- | --- |
| binary-escalation accuracy (n=12) | 83% | 83% | 83% |
| qa-open `contains_required` (n=36) | 22% | 17% | **28%** |
| qa-open `judge.correctness` | 11% | **19%** | **19%** |
| qa-open `judge.completeness` | 3% | **11%** | **11%** |
| Latency p50 / p95 (qa-open) | **0.9 / 1.1 s** | 1.7 / 2.0 s | 3.0 / 3.6 s |
| Output tokens (qa-open, 36 cases) | **3,186** | 4,040 | 6,737 |
| Run errors | 0 | 0 | 0 |

Cost was not computed: no prices are set in `config/endpoints.yaml`.

## Paired comparison (`aief compare`, McNemar mid-p)

| Base → candidate | judge.correctness | contains_required | binary-escalation |
| --- | --- | --- | --- |
| Haiku 4.5 → GPT-5.5 | +8 pts, p=0.22 | −6 pts, p=0.45 | 0, p=1.0 |
| Haiku 4.5 → Opus 5.5 | +8 pts, p=0.13 | +6 pts, p=0.55 | 0, p=1.0 |
| GPT-5.5 → Opus 5.5 | 0, p=1.0 | +11 pts, p=0.23 | 0, p=1.0 |

The larger models answer 3 to 4 more of the 36 open questions correctly, which at this sample size is
indistinguishable from chance.

## Findings

1. **The two classification misses are a prompt problem, not a model problem.** All three models labelled
   `esc-05` (a request for an enterprise price quote) and `esc-07` (a request to change a delivery address) as
   needing a human agent; the gold label is `no`. The system prompt only asks whether a message needs a human agent
   and never states where the line is. Writing the escalation rule into the prompt should fix both cases for every
   model at no extra cost.
2. **qa-open-helpdesk cannot separate the models.** It is a closed-book test about a fictional IT handbook that
   none of the models has seen, so it measures how well each one guesses company policy. The judge's reasons
   confirm this: answers miss specifics such as "the link is valid for 30 minutes" or invent steps such as a manager
   approval. A fair quality comparison needs the documents supplied, as in `rag-kb-qa`, or the handbook in the prompt.
3. **Opus 5.5 breaks the latency gate.** Its p95 of 3.3 s on binary-escalation failed the 3 s warn-level gate
   (exit code 3), and it produced about twice as many output tokens as Haiku 4.5.
4. **Possible judge bias.** The judge is a Claude model grading two Claude models and one GPT model. GPT-5.5 still
   tied Opus 5.5 on both judge metrics, so the bias does not look large. A Gemini judge agreed with it closely but
   passed 3 GPT-5.5 answers that Sonnet failed, and never the reverse: a hint that Sonnet is stricter on GPT, too
   small to conclude (see [Gemini as a second judge](#gemini-as-a-second-judge-partial)).
5. **Model settings.** The Claude 5.x and GPT models on Bedrock reject `temperature: 0`, so these endpoints set
   `temperature: null`. Reasoning-style models (Fable 5.2, Kimi K3.1, Grok 4.7) returned empty text with a
   20-token limit, so give them `max_tokens` of 4096 or more.
6. **aief does not count failed judge calls as errors.** During the Gemini run 104 of 216 judge calls failed. The
   summary still reported `run errors 0` and the command exited 0; the failed cases were silently dropped, which
   shows only as a smaller `n` (22 or 18 instead of 36) or as `metric did not run`. Check `n` in every judge row
   until this is fixed: judge failures should be counted and should give a non-zero exit code.

## Bedrock Evaluations (BYOI) cross-check

Haiku 4.5's answers to the first 5 qa-open cases were also graded by an Amazon Bedrock Evaluations job with
bring-your-own-inference responses (`aief export --to bedrock`), with Claude Sonnet 4.6 as the evaluator. Bedrock
scores on a graded scale, so it was more lenient than the binary `aief` judge:

| Case | Builtin.Correctness | Builtin.Completeness | Builtin.Helpfulness |
| --- | --- | --- | --- |
| hd-01 | 0.5 | 0.75 | 0.83 |
| hd-02 | 0.5 | 0.5 | 0.67 |
| hd-03 | 0.5 | 0.25 | 0.67 |
| hd-04 | 1.0 | 1.0 | 0.67 |
| hd-05 | 0.5 | 0.75 | 0.17 |

The `aief` judge failed all five. They disagree outright on hd-04, where Haiku added a manager-approval step that is
not in the reference. Scores from different tools are not comparable; compare models within one tool.

Note: the export writes every case in the dataset. Cases without a run get the placeholder "(empty answer)" and
were removed before submitting the job.

## Gemini as a second judge (partial)

The saved qa-open answers of all three models were re-graded with `gemini-3.5-flash` as the judge
(`taskspec.gemini.yaml`, endpoint `vertex-gemini-judge`), without regenerating them (`--runs`). This is a
non-Claude cross-check of the Sonnet 4.6 judge.

**How it was called.** Gemini on Vertex AI through Google's `google-genai` SDK (`genai.Client(vertexai=True)` and
`models.generate_content`), signed in with Application Default Credentials as a sandbox user (not a service
account). Gemini judges with aief's own rubric (`src/aief/data/judges.yaml`), the same prompt Sonnet received.

**What it is not.** This is not Google's managed Gen AI evaluation service (`client.evals.evaluate`,
`RubricMetric.GENERAL_QUALITY` / `FINAL_RESPONSE_MATCH`), and no Agents CLI or ADK metrics ran
(`final_response_quality`, `tool_use_quality`, `hallucination`, `tool_trajectory_avg_score`). Those need a Google
Cloud project without the sandbox's organisation policies; they would not apply to these question-and-answer use
cases anyway.

**Sandbox constraints.** In a `gcp-ai-sandb-*` sandbox only `gemini-3.5-flash` answered, and only on the `global`
endpoint; every other Gemini model and region returned 404 or was blocked by `constraints/vertexai.allowedModels`.
The `global` endpoint gives no data-residency guarantee. The sandbox expired during the run (`403`, then `401`, then
`invalid_grant: Account has been deleted`), so the grading is incomplete:

| Answers from | Metric | Graded | Agreement with Sonnet | Cohen's kappa | Disagreements |
| --- | --- | --- | --- | --- | --- |
| Haiku 4.5 | judge.correctness | 36 / 36 | 100% | 1.00 | none |
| Haiku 4.5 | judge.completeness | 36 / 36 | 97% | 0.65 | 1, Gemini passed |
| GPT-5.5 | judge.correctness | 22 / 36 | 86% | 0.68 | 3, Gemini passed |
| GPT-5.5 | judge.completeness | 18 / 36 | 100% | 1.00 | none |
| Opus 5.5 | both | 0 / 36 | - | - | - |

- **The two judges largely agree**, and every disagreement goes the same way: Gemini passing what Sonnet failed.
  With so few passes the kappa values are unstable; read them as "close", not as calibration.
- **No model comparison under Gemini yet.** The GPT-5.5 and Opus 5.5 gradings are incomplete, so a paired
  comparison against Haiku would compare different subsets of cases. Neither judge is calibrated against human labels.

## Next steps

- Finish the Gemini grading of GPT-5.5 and Opus 5.5 in a fresh sandbox, then compare the three models under both judges.
- Make failed judge calls count as errors in `aief run` (finding 6).
- Add an explicit escalation rule to the binary-escalation prompt and rerun all three models.
- Compare the models on `rag-kb-qa`, where the documents are provided.
- Calibrate the judges with human labels (`--hitl`, then `aief calibrate`).
- For Google's managed metrics (and Agents CLI hosted metrics), get a persistent Google Cloud project with billing and
  without the sandbox organisation policies, then use `aief export --to vertex`.
- Fill in `price_in_per_mtok` and `price_out_per_mtok` so the reports include cost.

## Reproduce

```bash
pip install -e ".[server,aws]"
for ep in bedrock-haiku bedrock-gpt-5-5 bedrock-opus-5-5; do
  aief run usecases/binary-escalation/taskspec.yaml --endpoint $ep --out out/cmp/bin-$ep
  aief run usecases/qa-open-helpdesk/taskspec.bedrock.yaml --endpoint $ep --out out/cmp/qa-$ep
done
aief compare out/cmp/qa-bedrock-haiku/results.jsonl out/cmp/qa-bedrock-opus-5-5/results.jsonl --metric judge.correctness

# Gemini as the judge: copy config/endpoints.yaml outside git, set `project` on vertex-gemini-judge, then
gcloud auth application-default login
for ep in bedrock-haiku bedrock-gpt-5-5 bedrock-opus-5-5; do
  aief run usecases/qa-open-helpdesk/taskspec.gemini.yaml --endpoints out/endpoints.gcp.yaml \
    --runs out/cmp/qa-$ep/runs.jsonl --out out/cmp/qa-gemini-$ep
done
```

Language models are not deterministic, so a rerun will give slightly different numbers.
