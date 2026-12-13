"""Framework adapters: the 'framework of frameworks' layer.

Every evaluation tool is a plug-in that reads the common format. An adapter does two things:
  export(spec, cases, runs) -> {filename: text}   native dataset + config/script for that tool
  metric_map                                       which native metric answers each aief metric
Adding a tool means adding one adapter; no dataset is ever rebuilt.

Exports default to BYOI (bring your own inference): the tool scores the answers already in runs.jsonl
instead of calling the model again, so every tool grades the *same* answers and results are comparable.
The generated scripts follow each vendor's documented API; pin package versions and run them once in
your own account before wiring them into CI.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import yaml

from ..metrics.agent import _names
from ..schema import Case, Run
from ..spec import TaskSpec

Files = dict[str, str]


@dataclass
class Adapter:
    name: str
    title: str
    kind: str                         # oss | csp-oss (open source from a cloud vendor) | managed
    vendor: str
    scenarios: set[str]               # model, rag, agent, multi_agent, skill
    export: Callable[[TaskSpec, list[Case], list[Run]], Files]
    byoi: str = "yes"                 # can it score answers you already have?
    judge_control: str = ""
    ci_gate: str = ""
    hitl: str = ""                    # human review / judge alignment support
    best_for: str = ""
    watch_out: str = ""
    install: str = ""
    run: str = ""
    metric_map: dict[str, str] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in ("name", "title", "kind", "vendor", "byoi", "judge_control", "ci_gate", "hitl",
                                           "best_for", "watch_out", "install", "run", "metric_map")}
        d["scenarios"] = sorted(self.scenarios)
        return d


# ---------- shared row builder -------------------------------------------------

def rows(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> list[dict[str, Any]]:
    """One flat record per case, joining the expectation with the first run for that case."""
    from ..runner import render

    rmap: dict[str, Run] = {}
    for r in runs:
        rmap.setdefault(r.case_id, r)
    out = []
    for c in cases:
        r, ref = rmap.get(c.id), c.reference
        prompt = render(spec.sut.prompt, {"input": c.input or "", **c.vars}).strip() if spec.sut.mode == "generate" else (c.input or "")
        reference = ref.answer or ref.label or ("；".join(ref.facts) if ref.facts else
                                               json.dumps(ref.expected_json, ensure_ascii=False) if ref.expected_json is not None else "")
        out.append({
            "id": c.id, "input": prompt, "question": c.input or str(c.vars.get("source", "")), "source": str(c.vars.get("source", "")),
            "output": r.output if r else "", "has_run": r is not None, "reference": reference, "label": ref.label,
            "required": ref.required, "facts": ref.facts, "rubric": c.rubric or "", "assertions": ref.assertions,
            "answerable": ref.answerable, "gold_doc_ids": ref.gold_doc_ids,
            "contexts": [{"doc_id": d.doc_id, "text": d.text} for d in (r.retrieved if r else [])],
            "expected_tools": _names(ref.expected_tool_calls), "expected_tool_calls": [t.model_dump(exclude_none=True) for t in ref.expected_tool_calls],
            "tools": _names(r.tool_calls) if r else [], "tool_calls": [t.model_dump(exclude_none=True) for t in (r.tool_calls if r else [])],
            "expected_handoffs": ref.expected_handoffs, "handoffs": r.handoffs if r else [], "system": r.system if r else spec.sut.endpoint,
        })
    return out


def _jsonl(items: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)


def _names_of(spec: TaskSpec) -> set[str]:
    return {m.name for m in spec.metrics or []} | {j.name for j in spec.judges}


def _criterion(spec: TaskSpec, judge: str) -> str:
    from ..judge import JUDGES

    j = next((x for x in spec.judges if x.name == f"judge.{judge}"), None)
    return (j.criterion if j and j.criterion else JUDGES[judge]["criterion"])


# ---------- promptfoo ------------------------------------------------------------

def _js_regex(pattern: str) -> tuple[str, str]:
    flags = "i" if pattern.startswith("(?i)") else ""
    return pattern.removeprefix("(?i)").replace("/", r"\/"), flags


def _pf_provider(name: str) -> dict[str, Any]:
    """Map an aief endpoint to a promptfoo provider entry; unknown endpoints become a REPLACE_ME placeholder."""
    from ..providers import load_endpoints

    ep = load_endpoints().get(name)
    if ep is None or ep.provider == "mock":
        return {"id": f"REPLACE_ME:{name}", "label": name}
    if ep.provider == "bedrock":
        return {"id": f"bedrock:converse:{ep.model}", "label": name, "config": {"region": ep.region or "us-east-1", "temperature": 0, "maxTokens": ep.max_tokens}}
    if ep.provider == "azure_openai":
        host = re.sub(r"^https?://|/openai.*$", "", ep.base_url or "")
        return {"id": f"azure:chat:{ep.model}", "label": name, "config": {"apiHost": host, "max_completion_tokens": ep.max_tokens}}
    if ep.provider == "vertex":
        return {"id": f"vertex:{ep.model}", "label": name, "config": {"region": ep.region or "global", "temperature": 0}}
    return {"id": f"openai:chat:{ep.model}", "label": name, "config": {"apiBaseUrl": ep.base_url, "temperature": 0}}


def _promptfoo(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    names, data = _names_of(spec), rows(spec, cases, runs)
    byoi = bool(runs)
    params = {m.name: m.params for m in spec.metrics or []}
    judge_ep = spec.judges[0].endpoint if spec.judges else "judge"
    tests = []
    for r in data:
        a: list[dict[str, Any]] = []
        for req in r["required"] if "contains_required" in names else []:
            a.append({"type": "icontains", "value": req, "metric": "contains_required"} if isinstance(req, str)
                     else {"type": "icontains-any", "value": list(req), "metric": "contains_required"})
        if "exact_match" in names and r["reference"]:
            a.append({"type": "equals", "value": r["reference"], "metric": "exact_match"})
        for n in ("regex_extract_match", "parse_ok", "regex_match"):
            if n in names:
                pat, flags = _js_regex(params[n].get("pattern", ".+"))
                if n == "regex_extract_match" and r["label"] is not None:
                    js = (f"(() => {{ const m = [...output.matchAll(/{pat}/g{flags})]; if (!m.length) return false; "
                          f"const hit = m[{'m.length - 1' if params[n].get('which') == 'last' else '0'}]; "
                          f"return (hit[1] || hit[0]).toLowerCase() === {json.dumps(str(r['label']).lower())}; }})()")
                    a.append({"type": "javascript", "value": js, "metric": n})
                elif n != "regex_extract_match":
                    a.append({"type": "javascript", "value": f"/{pat}/{flags}.test(output)", "metric": n})
        if "label_match" in names and r["label"] is not None:
            a.append({"type": "icontains", "value": r["label"], "metric": "label_match"})
        if "json_valid" in names or "json_schema" in names:
            a.append({"type": "contains-json", **({"value": params["json_schema"]["schema"]} if "json_schema" in names and params["json_schema"].get("schema") else {}),
                      "metric": "json_schema" if "json_schema" in names else "json_valid"})
        if "length_limit" in names:
            a.append({"type": "javascript", "value": f"output.trim().length <= {params['length_limit'].get('max_chars', 1000)}", "metric": "length_limit"})
        if "rouge_l" in names and r["reference"]:
            a.append({"type": "rouge-n", "value": r["reference"], "threshold": 0.3, "metric": "rouge"})
        if "tool_selection" in names and byoi:
            a.append({"type": "javascript", "metric": "tool_selection",
                      "value": "(() => { const got = new Set(JSON.parse(context.vars.tools)); const exp = new Set(JSON.parse(context.vars.expected_tools)); "
                               "return got.size === exp.size && [...exp].every(t => got.has(t)); })()"})
        if "trajectory_in_order" in names and byoi:
            a.append({"type": "javascript", "metric": "trajectory_in_order",
                      "value": "(() => { const got = JSON.parse(context.vars.tools); let i = 0; "
                               "for (const e of JSON.parse(context.vars.expected_tools)) { i = got.indexOf(e, i); if (i < 0) return false; i++; } return true; })()"})
        if "judge.correctness" in names and r["reference"]:
            a.append({"type": "llm-rubric", "metric": "correctness",
                      "value": f"{_criterion(spec, 'correctness')}\nReference: {r['reference']}"})
        if "judge.faithfulness" in names and (r["contexts"] or r["source"]):
            a.append({"type": "context-faithfulness", "threshold": 0.7, "metric": "faithfulness"})
        if "judge.relevance" in names:
            a.append({"type": "answer-relevance", "threshold": 0.7, "metric": "relevance"})
        for j in ("rubric", "instruction_following", "coverage", "translation_adequacy", "goal_success", "assertions", "completeness"):
            if f"judge.{j}" in names:
                extra = r["rubric"] or "\n".join(r["facts"] or r["assertions"]) or r["reference"]
                a.append({"type": "llm-rubric", "metric": j, "value": f"{_criterion(spec, j)}\n{extra}".strip()})
        v: dict[str, Any] = {"question": r["question"]}
        if byoi:
            v["answer"] = r["output"]
        else:
            v["input"] = r["input"]
        if r["contexts"] or r["source"]:
            v["context"] = "\n\n".join(f"[{c['doc_id']}] {c['text']}" for c in r["contexts"]) or r["source"]
        if r["expected_tools"]:
            v["expected_tools"], v["tools"] = json.dumps(r["expected_tools"]), json.dumps(r["tools"])
        tests.append({"description": r["id"], "vars": v, "assert": a})
    cfg: dict[str, Any] = {
        "description": f"{spec.id} ({spec.task}, {spec.scenario})" + (" - scores precomputed answers, no model call" if byoi else ""),
        "prompts": ["{{answer}}"] if byoi else ([json.dumps([{"role": "system", "content": spec.sut.system}, {"role": "user", "content": "{{input}}"}], ensure_ascii=False)]
                                                if spec.sut.system else ["{{input}}"]),
        "providers": [{"id": "echo", "label": "precomputed-output"}] if byoi else [_pf_provider(spec.sut.endpoint)],
        "defaultTest": {"options": {"provider": _pf_provider(judge_ep)["id"]}},
        "tests": tests,
    }
    head = ("# Generated by aief. Replace REPLACE_ME with a promptfoo provider id, for example:\n"
            "#   bedrock:converse:us.anthropic.claude-sonnet-4-6   azure:chat:<deployment>   vertex:gemini-3.5-flash\n"
            "# Run:  PROMPTFOO_DISABLE_TELEMETRY=1 npx promptfoo@latest eval -c promptfooconfig.yaml --no-share -o junit.xml -o results.json\n"
            "# Exit code 100 means at least one assertion failed (or the pass rate is under PROMPTFOO_PASS_RATE_THRESHOLD).\n")
    return {"promptfooconfig.yaml": head + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=140)}


# ---------- DeepEval --------------------------------------------------------------

def _deepeval(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    names, data = _names_of(spec), rows(spec, cases, runs)
    metrics = []
    if "judge.correctness" in names or spec.task.startswith("qa"):
        metrics.append('GEval(name="correctness", criteria=%r, evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT], threshold=0.7, model=JUDGE)' % _criterion(spec, "correctness"))
    if spec.scenario == "rag":
        metrics += ["FaithfulnessMetric(threshold=0.7, model=JUDGE)", "AnswerRelevancyMetric(threshold=0.7, model=JUDGE)",
                    "ContextualRecallMetric(threshold=0.7, model=JUDGE)", "ContextualPrecisionMetric(threshold=0.7, model=JUDGE)"]
    if spec.scenario in ("agent", "multi_agent", "skill"):
        metrics.append("ToolCorrectnessMetric()")
    if spec.task == "summarization":
        metrics.append("SummarizationMetric(threshold=0.7, model=JUDGE)")
    if not metrics:
        metrics.append('GEval(name="rubric", criteria="The output satisfies the task and the expected output.", evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT], model=JUDGE)')
    metrics_block = ",\n    ".join(metrics)
    test = f'''"""Generated by aief for {spec.id}. Scores the answers in deepeval_cases.jsonl (no model call).

pip install deepeval pytest
DEEPEVAL_TELEMETRY_OPT_OUT=1 deepeval test run test_{spec.id.replace("-", "_")}.py     # or: pytest --junitxml=junit.xml
"""
import json
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                              FaithfulnessMetric, GEval, SummarizationMetric, ToolCorrectnessMetric)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall

# Judge model: pass a DeepEval model object for Bedrock / Azure OpenAI / Gemini, or a model name.
# Always set it explicitly, otherwise DeepEval falls back to its OpenAI default.
JUDGE = None  # e.g. AmazonBedrockModel(model_id="us.anthropic.claude-sonnet-4-6", region_name="us-east-1")

ROWS = [json.loads(l) for l in Path(__file__).with_name("deepeval_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
METRICS = [
    {metrics_block},
]


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_case(row):
    case = LLMTestCase(
        input=row["input"],
        actual_output=row["actual_output"],
        expected_output=row.get("expected_output"),
        retrieval_context=row.get("retrieval_context"),
        tools_called=[ToolCall(name=t) for t in row.get("tools_called", [])],
        expected_tools=[ToolCall(name=t) for t in row.get("expected_tools", [])],
    )
    assert_test(case, METRICS)
'''
    ds = [{"id": r["id"], "input": r["question"] or r["input"], "actual_output": r["output"], "expected_output": r["reference"] or None,
           "retrieval_context": [c["text"] for c in r["contexts"]] or ([r["source"]] if r["source"] else None),
           "tools_called": r["tools"], "expected_tools": r["expected_tools"]} for r in data]
    return {f"test_{spec.id.replace('-', '_')}.py": test, "deepeval_cases.jsonl": _jsonl(ds)}


# ---------- Ragas -------------------------------------------------------------------

def _ragas(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data = rows(spec, cases, runs)
    ds = [{"user_input": r["question"], "response": r["output"], "reference": r["reference"] or None,
           "retrieved_contexts": [c["text"] for c in r["contexts"]], "retrieved_context_ids": [c["doc_id"] for c in r["contexts"]],
           "reference_context_ids": r["gold_doc_ids"]} for r in data]
    script = f'''"""Generated by aief for {spec.id}. Ragas as a metric library over precomputed answers.

pip install ragas   (pin the version: 0.4 moved from evaluate() to experiment(); this script uses the
dataset schema, which is the stable part, and the classic evaluate() entry point)
RAGAS_DO_NOT_TRACK=true python run_ragas.py
"""
import json
from pathlib import Path

from ragas import EvaluationDataset, evaluate
from ragas.metrics import Faithfulness, FactualCorrectness, IDBasedContextPrecision, IDBasedContextRecall, ResponseRelevancy

rows = [json.loads(l) for l in Path(__file__).with_name("ragas_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
dataset = EvaluationDataset.from_list(rows)

judge_llm = None        # wrap your Bedrock / Azure OpenAI / Gemini chat model; never rely on the default
embeddings = None       # needed by ResponseRelevancy

result = evaluate(
    dataset=dataset,
    metrics=[IDBasedContextRecall(), IDBasedContextPrecision(),      # deterministic: compare document ids
             Faithfulness(), FactualCorrectness(), ResponseRelevancy()],   # LLM-graded
    llm=judge_llm, embeddings=embeddings,
)
df = result.to_pandas()
df.to_json("ragas_results.jsonl", orient="records", lines=True, force_ascii=False)
print(df.mean(numeric_only=True))
'''
    return {"ragas_dataset.jsonl": _jsonl(ds), "run_ragas.py": script}


# ---------- MLflow 3 ------------------------------------------------------------------

def _mlflow(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data = rows(spec, cases, runs)
    ds = [{"inputs": {"id": r["id"], "question": r["question"],
                      **({"context": "\n\n".join(f"[{c['doc_id']}] {c['text']}" for c in r["contexts"]) or r["source"]} if (r["contexts"] or r["source"]) else {})},
           "outputs": {"answer": r["output"], **({"tools": r["tools"]} if r["tools"] else {})},
           "expectations": {k: v for k, v in {"expected_response": r["reference"], "expected_facts": r["facts"], "required": r["required"],
                                              "answerable": r["answerable"], "expected_tools": r["expected_tools"]}.items() if v not in (None, "", [])}}
          for r in data]
    script = f'''"""Generated by aief for {spec.id}. MLflow 3 GenAI evaluation over precomputed answers.

pip install "mlflow>=3.14"
MLFLOW_TRACKING_URI=http://your-mlflow:5000 MLFLOW_DISABLE_TELEMETRY=true python run_mlflow_eval.py
"""
import json
from pathlib import Path
from typing import Literal

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Correctness, RelevanceToQuery, scorer

JUDGE = "bedrock:/us.anthropic.claude-sonnet-4-6"      # or azure:/<deployment>, vertex_ai:/<model>; always explicit

data = [json.loads(l) for l in Path(__file__).with_name("mlflow_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


@scorer
def contains_required(outputs: dict, expectations: dict) -> Feedback:       # deterministic: this is the blocking gate
    answer = outputs.get("answer", "").lower()
    missing = [r for r in expectations.get("required", [])
               if not any(o.lower() in answer for o in ([r] if isinstance(r, str) else r))]
    return Feedback(value=0.0 if missing else 1.0, rationale=f"missing={{missing}}")


faithfulness = make_judge(
    name="faithfulness",
    instructions=("The question and the retrieved passages are in {{{{ inputs }}}}. The answer is in {{{{ outputs }}}}. "
                  "Answer 'yes' if every factual claim in the answer is supported by the passages, or the answer correctly "
                  "says the passages do not contain the information. Otherwise answer 'no'."),
    feedback_value_type=Literal["yes", "no"],
    model=JUDGE,
)

mlflow.set_experiment("{spec.id}")
with mlflow.start_run(run_name="{spec.id}"):
    result = mlflow.genai.evaluate(
        data=data,
        scorers=[contains_required, Correctness(model=JUDGE), RelevanceToQuery(model=JUDGE){", faithfulness" if spec.scenario == "rag" or spec.task == "summarization" else ""}],
    )
print(result.metrics)
'''
    return {"mlflow_dataset.jsonl": _jsonl(ds), "run_mlflow_eval.py": script}


# ---------- Strands Agents Evals ------------------------------------------------------

def _strands(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data = rows(spec, cases, runs)
    multi = spec.scenario == "multi_agent"
    ds = [{"id": r["id"], "input": r["question"], "expected_output": r["reference"] or "；".join(map(str, r["required"])),
           "expected_trajectory": r["expected_handoffs"] + r["expected_tools"] if multi else r["expected_tools"],
           "output": r["output"], "trajectory": (r["handoffs"] + r["tools"]) if multi else r["tools"]} for r in data]
    script = f'''"""Generated by aief for {spec.id}. Strands Agents Evals over precomputed outputs and trajectories.

pip install strands-agents strands-agents-evals
python run_strands_evals.py       # exits 1 when any case fails
"""
import asyncio
import json
from pathlib import Path

from strands.models import BedrockModel
from strands_evals import Case, Experiment
from strands_evals.evaluators import OutputEvaluator, TrajectoryEvaluator

rows = [json.loads(l) for l in Path(__file__).with_name("strands_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
judge = BedrockModel(model_id="us.anthropic.claude-sonnet-4-6", region_name="us-east-1", temperature=0.0, max_tokens=1024)

cases = [Case[str, str](name=r["id"], input=r["input"], expected_output=r["expected_output"],
                        expected_trajectory=r["expected_trajectory"]) for r in rows]
outputs = {{r["id"]: {{"output": r["output"], "trajectory": r["trajectory"]}} for r in rows}}


def task(case: Case) -> dict:          # returns what the agent already did; swap in a live agent call to re-run it
    return outputs[case.name]


experiment = Experiment(cases=cases, evaluators=[
    OutputEvaluator(rubric={_criterion(spec, "correctness")!r}, model=judge, name="correctness"),
    TrajectoryEvaluator(rubric="The trajectory contains the expected {"agents and tools" if multi else "tools"} in order; extra steps are a minor issue, missing or wrong ones fail.",
                        model=judge, name="trajectory"),
])
reports = asyncio.run(experiment.run_evaluations_async(task, max_workers=4))
if not all(all(r.test_passes) for r in reports):
    raise SystemExit(1)
'''
    return {"strands_cases.jsonl": _jsonl(ds), "run_strands_evals.py": script}


# ---------- Google ADK ------------------------------------------------------------------

def _adk(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data = rows(spec, cases, runs)
    ds = [{"id": r["id"], "question": r["question"], "reference_answer": r["reference"], "expected_tools": r["expected_tools"],
           "expected_tool_calls": r["expected_tool_calls"]} for r in data]
    config = {"criteria": {"tool_trajectory_avg_score": {"threshold": 0.8, "match_type": "IN_ORDER", "ignore_args": True},
                           "final_response_match_v2": 0.8,
                           "response_match_score": 0.0}}
    script = f'''"""Generated by aief for {spec.id}. ADK re-runs the agent, so this needs your ADK agent module.

pip install "google-adk[eval]"
python run_adk_eval.py
response_match_score is ROUGE-1 and cannot tokenise Chinese, so its threshold is 0; final_response_match_v2 is the LLM-judged match.
"""
import asyncio
import json
from pathlib import Path

from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_case import EvalCase, IntermediateData, Invocation
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

here = Path(__file__).parent
rows = [json.loads(l) for l in (here / "adk_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

eval_set = EvalSet(eval_set_id="{spec.id.replace("-", "_")}", name="{spec.title or spec.id}", eval_cases=[
    EvalCase(eval_id=r["id"], conversation=[Invocation(
        invocation_id=f"{{r['id']}}-turn1",
        user_content=types.Content(role="user", parts=[types.Part(text=r["question"])]),
        final_response=types.Content(role="model", parts=[types.Part(text=r["reference_answer"])]),
        intermediate_data=IntermediateData(tool_uses=[types.FunctionCall(name=t["name"], args=t.get("args", {{}})) for t in r["expected_tool_calls"]]),
    )]) for r in rows
])
eval_config = EvalConfig.model_validate(json.loads((here / "test_config.json").read_text(encoding="utf-8")))

asyncio.run(AgentEvaluator.evaluate_eval_set(
    agent_module="your_agent_package",      # module path that exposes root_agent
    eval_set=eval_set, eval_config=eval_config, num_runs=1,
))
'''
    return {"adk_cases.jsonl": _jsonl(ds), "test_config.json": json.dumps(config, indent=2), "run_adk_eval.py": script}


# ---------- Amazon Bedrock Evaluations (BYOI) ---------------------------------------------

def _bedrock(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data, rag = rows(spec, cases, runs), spec.scenario == "rag"
    src = f"{spec.id}-source"
    if rag:
        ds = [{"conversationTurns": [{
            "prompt": {"content": [{"text": r["question"]}]},
            "referenceResponses": [{"content": [{"text": r["reference"] or "(no answer in the knowledge base)"}]}],
            "output": {"text": r["output"] or "(empty answer)", "modelIdentifier": r["system"], "knowledgeBaseIdentifier": src,
                       "retrievedPassages": {"retrievalResults": [{"name": c["doc_id"], "content": {"text": c["text"]}} for c in r["contexts"]]}}}]}
              for r in data]
        metrics = ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Faithfulness", "Builtin.Helpfulness", "Builtin.LogicalCoherence"]
        inference = f'{{"ragConfigs": [{{"precomputedRagSourceConfig": {{"retrieveAndGenerateSourceConfig": {{"ragSourceIdentifier": "{src}"}}}}}}]}}'
    else:
        ds = [{"prompt": r["input"] or r["question"], "referenceResponse": r["reference"], "category": spec.task,
               "modelResponses": [{"response": r["output"] or "(empty answer)", "modelIdentifier": src}]} for r in data]
        metrics = ["Builtin.Correctness", "Builtin.Completeness", "Builtin.Helpfulness"]
        inference = f'{{"models": [{{"precomputedInferenceSource": {{"inferenceSourceIdentifier": "{src}"}}}}]}}'
    script = f'''"""Generated by aief for {spec.id}. Amazon Bedrock Evaluations with bring-your-own-inference responses.

Bedrock only grades: it does not call the generator, so the answers can come from any cloud.
Needs an S3 bucket and an evaluation service role. Jobs are asynchronous (minutes to hours): use on main / nightly.
Limits to respect: 1,000 prompts per dataset, 4 KB per prompt.
"""
import json
import time

import boto3

REGION, BUCKET, ROLE_ARN = "us-east-1", "YOUR-EVAL-BUCKET", "arn:aws:iam::123456789012:role/YOUR-BEDROCK-EVAL-ROLE"
JUDGE = "us.anthropic.claude-sonnet-4-6"            # pin the evaluator model id
KEY = "byoi-input/{spec.id}.jsonl"

boto3.client("s3", region_name=REGION).upload_file("bedrock_dataset.jsonl", BUCKET, KEY)
bedrock = boto3.client("bedrock", region_name=REGION)
job = bedrock.create_evaluation_job(
    jobName=f"{spec.id}-{{int(time.time())}}",
    roleArn=ROLE_ARN,
    applicationType="{"RagEvaluation" if rag else "ModelEvaluation"}",
    evaluationConfig={{"automated": {{
        "datasetMetricConfigs": [{{
            "taskType": "General",
            "dataset": {{"name": "{spec.id}", "datasetLocation": {{"s3Uri": f"s3://{{BUCKET}}/{{KEY}}"}}}},
            "metricNames": {json.dumps(metrics)},
        }}],
        "evaluatorModelConfig": {{"bedrockEvaluatorModels": [{{"modelIdentifier": JUDGE}}]}},
    }}}},
    inferenceConfig={inference},
    outputDataConfig={{"s3Uri": f"s3://{{BUCKET}}/byoi-output/"}},
)
while (status := bedrock.get_evaluation_job(jobIdentifier=job["jobArn"])["status"]) in ("InProgress", "Stopping"):
    time.sleep(60)
print(status, "-> read per-record scores from *_output.jsonl under the output prefix (automatedEvaluationResult.scores[])")
'''
    return {"bedrock_dataset.jsonl": _jsonl(ds), "create_evaluation_job.py": script}


# ---------- Microsoft Foundry / azure-ai-evaluation ----------------------------------------

def _azure(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data, agent = rows(spec, cases, runs), spec.scenario in ("agent", "multi_agent", "skill")
    ds = [{k: v for k, v in {"id": r["id"], "query": r["question"], "response": r["output"],
                             "context": "\n\n".join(c["text"] for c in r["contexts"]) or r["source"] or None,
                             "ground_truth": r["reference"] or None,
                             "tool_calls": [{"type": "tool_call", "name": t["name"], "arguments": t.get("args", {})} for t in r["tool_calls"]] if agent else None}.items()
           if v is not None} for r in data]
    has_ctx = any("context" in d for d in ds)
    local = f'''"""Generated by aief for {spec.id}. azure-ai-evaluation running on the CI runner (judge = any OpenAI-compatible endpoint).

pip install azure-ai-evaluation
OPENAI_COMPAT_BASE_URL=... OPENAI_COMPAT_API_KEY=... OPENAI_COMPAT_MODEL=... python run_local_eval.py
"""
import os

from azure.ai.evaluation import (F1ScoreEvaluator, GroundednessEvaluator, OpenAIModelConfiguration,
                                 RelevanceEvaluator, ResponseCompletenessEvaluator, evaluate)

cfg = OpenAIModelConfiguration(base_url=os.environ["OPENAI_COMPAT_BASE_URL"], api_key=os.environ.get("OPENAI_COMPAT_API_KEY", ""),
                               model=os.environ["OPENAI_COMPAT_MODEL"])     # or AzureOpenAIModelConfiguration(...)
col = lambda *cols: {{"column_mapping": {{c: "${{data." + c + "}}" for c in cols}}}}
evaluators = {{"relevance": RelevanceEvaluator(cfg), "response_completeness": ResponseCompletenessEvaluator(cfg), "f1_score": F1ScoreEvaluator()}}
config = {{"relevance": col("query", "response"), "response_completeness": col("response", "ground_truth"), "f1_score": col("response", "ground_truth")}}
{"evaluators['groundedness'] = GroundednessEvaluator(cfg); config['groundedness'] = col('query', 'response', 'context')" if has_ctx else "# add GroundednessEvaluator when rows carry `context`"}
# Agents: IntentResolutionEvaluator, TaskAdherenceEvaluator, ToolCallAccuracyEvaluator (rows also need tool_definitions).

result = evaluate(data="azure_dataset.jsonl", evaluators=evaluators, evaluator_config=config, output_path="azure_results.json")
print(result["metrics"])       # quality scores are 1-5: divide by 5 before comparing with 0-1 gates
'''
    criteria = [("relevance", '{"query": "{{item.query}}", "response": "{{item.response}}"}')]
    if has_ctx:
        criteria.insert(0, ("groundedness", '{"query": "{{item.query}}", "response": "{{item.response}}", "context": "{{item.context}}"}'))
    if agent:
        criteria = [("task_adherence", '{"query": "{{item.query}}", "response": "{{item.response}}"}')] + criteria
    crit = ",\n        ".join(f'{{"type": "azure_ai_evaluator", "name": "{n}", "evaluator_name": "builtin.{n}", '
                              f'"initialization_parameters": {{"deployment_name": DEPLOYMENT}}, "data_mapping": {m}}}' for n, m in criteria)
    cloud = f'''"""Generated by aief for {spec.id}. Microsoft Foundry cloud evaluation through the OpenAI-compatible Evals API.

pip install "azure-ai-projects>=2.11" azure-identity
AZURE_AI_PROJECT_ENDPOINT=https://<account>.services.ai.azure.com/api/projects/<project> python run_cloud_eval.py
The CI identity needs the Foundry User role at the account level when evaluators call a model deployment.
"""
import json
import os
import time
from pathlib import Path

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

DEPLOYMENT = os.environ.get("AZURE_JUDGE_DEPLOYMENT", "YOUR-JUDGE-DEPLOYMENT")
rows = [json.loads(l) for l in Path("azure_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
schema = {{"type": "object", "properties": {{k: {{"type": "string"}} for k in ("query", "response", "context", "ground_truth")}}, "required": ["query", "response"]}}

client = AIProjectClient(endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"], credential=DefaultAzureCredential()).get_openai_client()
evaluation = client.evals.create(
    name="{spec.id}",
    data_source_config={{"type": "custom", "item_schema": schema, "include_sample_schema": False}},
    testing_criteria=[
        {crit},
    ],
)
run = client.evals.runs.create(eval_id=evaluation.id, name="{spec.id}-" + os.environ.get("CI_PIPELINE_ID", "local"),
                               data_source={{"type": "jsonl", "source": {{"type": "file_content", "content": [{{"item": r}} for r in rows]}}}})
while (run := client.evals.runs.retrieve(run.id, eval_id=evaluation.id)).status not in ("completed", "failed", "canceled"):
    time.sleep(15)
print(run.status, run.result_counts, run.report_url)
if run.status != "completed" or run.result_counts.errored:
    raise SystemExit(1)
'''
    return {"azure_dataset.jsonl": _jsonl(ds), "run_local_eval.py": local, "run_cloud_eval.py": cloud}


# ---------- Google Cloud Gen AI evals -----------------------------------------------------------

def _vertex(spec: TaskSpec, cases: list[Case], runs: list[Run]) -> Files:
    data = rows(spec, cases, runs)
    ds = [{k: v for k, v in {"prompt": r["question"], "response": r["output"], "reference": r["reference"] or None,
                             "context": "\n\n".join(c["text"] for c in r["contexts"]) or r["source"] or None}.items() if v is not None} for r in data]
    has_ctx = any("context" in d for d in ds)
    script = f'''"""Generated by aief for {spec.id}. Gen AI evals (Gemini Enterprise Agent Platform, formerly Vertex AI) on BYO responses.

pip install "google-cloud-aiplatform[evaluation]" pandas      (pin 2.x exactly; 2.0.0 was yanked)
GOOGLE_CLOUD_PROJECT=... python run_genai_eval.py
Managed judging runs in US / EU / global only: send de-identified data. Pin metric versions in CI
(safety v3 scores 1 = violation, the opposite of v1). There is no managed retrieval metric: keep hit@k in aief.
"""
import os

import pandas as pd
import vertexai as platform                 # SDK 2.x also exposes `agentplatform`
from vertexai import types

client = platform.Client(project=os.environ["GOOGLE_CLOUD_PROJECT"], location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
df = pd.read_json("vertex_dataset.jsonl", lines=True)

metrics = [types.RubricMetric.GENERAL_QUALITY, types.RubricMetric.FINAL_RESPONSE_MATCH]
{"metrics.append(types.RubricMetric.GROUNDING)" if has_ctx else "# add types.RubricMetric.GROUNDING when rows carry `context`"}
{"metrics += [types.RubricMetric.FINAL_RESPONSE_QUALITY, types.RubricMetric.TOOL_USE_QUALITY]   # agent runs need intermediate_events" if spec.scenario in ("agent", "multi_agent") else ""}
result = client.evals.evaluate(dataset=types.EvaluationDataset(eval_dataset_df=df), metrics=metrics)
for m in result.summary_metrics:        # each carries mean_score and pass_rate
    print(m)
'''
    return {"vertex_dataset.jsonl": _jsonl(ds), "run_genai_eval.py": script}


# ---------- registry ---------------------------------------------------------------------------------

ALL = {"model", "rag", "agent", "multi_agent", "skill"}

ADAPTERS: dict[str, Adapter] = {a.name: a for a in [
    Adapter("promptfoo", "promptfoo", "oss", "OpenAI (MIT)", {"model", "rag", "agent", "skill"}, _promptfoo,
            judge_control="any provider; set it explicitly", ci_gate="exit code 100, native JUnit, pass-rate threshold env var",
            hitl="web viewer for manual review; no agreement statistics",
            best_for="declarative prompt/model regression matrices and red teaming in CI",
            watch_out="telemetry on by default; --share uploads results; trajectory:* assertions need tracing",
            install="npm i -g promptfoo", run="promptfoo eval -c promptfooconfig.yaml --no-share -o junit.xml",
            metric_map={"contains_required": "icontains / icontains-any", "exact_match": "equals", "regex_match": "regex",
                        "regex_extract_match": "javascript", "json_valid": "contains-json", "json_schema": "contains-json + schema",
                        "rouge_l": "rouge-n", "judge.correctness": "llm-rubric", "judge.faithfulness": "context-faithfulness",
                        "judge.relevance": "answer-relevance", "judge.context_relevance": "context-relevance",
                        "tool_selection": "trajectory:tool-used", "trajectory_in_order": "trajectory:tool-sequence",
                        "judge.goal_success": "trajectory:goal-success"}),
    Adapter("deepeval", "DeepEval", "oss", "Confident AI (Apache-2.0)", ALL, _deepeval,
            judge_control="any model object; defaults to OpenAI if unset", ci_gate="pytest assert_test, exit code, --junitxml",
            hitl="in the paid platform; library has none",
            best_for="pytest-style metric library: RAG, agents, multi-turn, tool correctness",
            watch_out="frequent major versions; telemetry on by default (DEEPEVAL_TELEMETRY_OPT_OUT=1)",
            install="pip install deepeval", run="deepeval test run test_*.py",
            metric_map={"judge.correctness": "GEval", "judge.faithfulness": "FaithfulnessMetric", "judge.relevance": "AnswerRelevancyMetric",
                        "recall_at_k": "ContextualRecallMetric (LLM)", "precision_at_k": "ContextualPrecisionMetric (LLM)",
                        "tool_selection": "ToolCorrectnessMetric", "step_efficiency": "StepEfficiencyMetric",
                        "judge.goal_success": "TaskCompletionMetric", "judge.coverage": "SummarizationMetric"}),
    Adapter("ragas", "Ragas", "oss", "Vibrant Labs (Apache-2.0)", {"rag", "agent"}, _ragas,
            judge_control="LLM and embeddings wrappers you pass in", ci_gate="your own assertion on the result frame",
            hitl="none", best_for="RAG metrics, including id-based retrieval precision/recall, and test-set generation",
            watch_out="0.4 replaced evaluate() with experiment(); pin the version and isolate behind this adapter",
            install="pip install ragas", run="python run_ragas.py",
            metric_map={"recall_at_k": "IDBasedContextRecall", "precision_at_k": "IDBasedContextPrecision", "judge.faithfulness": "Faithfulness",
                        "judge.correctness": "FactualCorrectness", "judge.relevance": "ResponseRelevancy", "tool_selection": "ToolCallAccuracy",
                        "judge.goal_success": "AgentGoalAccuracyWithReference"}),
    Adapter("mlflow", "MLflow 3 GenAI", "oss", "Linux Foundation (Apache-2.0)", ALL, _mlflow,
            judge_control="bedrock:/, azure:/, vertex_ai:/ URIs; set explicitly", ci_gate="@mlflow.test pytest plugin or your own threshold check",
            hitl="labelling sessions and judge alignment (MemAlign / SIMBA) from human feedback",
            best_for="one self-hosted store for traces, eval runs, judge alignment and online scoring",
            watch_out="Safety and RetrievalRelevance judges are Databricks-managed only; multi-turn judges are experimental",
            install='pip install "mlflow>=3.14"', run="python run_mlflow_eval.py",
            metric_map={"judge.correctness": "Correctness", "judge.relevance": "RelevanceToQuery", "judge.faithfulness": "RetrievalGroundedness / make_judge",
                        "judge.context_relevance": "RetrievalRelevance", "tool_selection": "ToolCallCorrectness", "step_efficiency": "ToolCallEfficiency",
                        "contains_required": "@scorer (custom)"}),
    Adapter("strands", "Strands Agents Evals", "csp-oss", "AWS (Apache-2.0)", {"agent", "multi_agent", "skill", "model"}, _strands,
            judge_control="any Strands model (Bedrock by default)", ci_gate="raise SystemExit(1) on failed cases",
            hitl="none", best_for="agent output + trajectory evaluation, simulated users, multi-agent interactions",
            watch_out="community-supported; pair with AgentCore Evaluations for production traces",
            install="pip install strands-agents-evals", run="python run_strands_evals.py",
            metric_map={"judge.correctness": "OutputEvaluator", "trajectory_in_order": "TrajectoryEvaluator", "tool_selection": "ToolSelectionAccuracyEvaluator",
                        "tool_args_match": "ToolParameterAccuracyEvaluator", "judge.goal_success": "GoalSuccessRateEvaluator",
                        "handoff_in_order": "InteractionsEvaluator", "judge.faithfulness": "FaithfulnessEvaluator"}),
    Adapter("adk", "Google ADK eval", "csp-oss", "Google (Apache-2.0)", {"agent", "multi_agent"}, _adk, byoi="no (re-runs the agent)",
            judge_control="ADK judge criteria can point at any model; managed criteria run on Gen AI evals",
            ci_gate="pytest AgentEvaluator.evaluate(); agents-cli eval run --fail-under exits 1",
            hitl="none", best_for="regression tests for ADK agents: tool trajectory and final response",
            watch_out="default trajectory match is exact; response_match_score (ROUGE-1) does not work for Chinese",
            install='pip install "google-adk[eval]"', run="python run_adk_eval.py",
            metric_map={"trajectory_exact": "tool_trajectory_avg_score (EXACT)", "trajectory_in_order": "tool_trajectory_avg_score (IN_ORDER)",
                        "judge.correctness": "final_response_match_v2", "rouge_l": "response_match_score", "judge.goal_success": "rubric_based_final_response_quality_v1"}),
    Adapter("bedrock", "Amazon Bedrock Evaluations", "managed", "AWS", {"model", "rag"}, _bedrock,
            judge_control="choose from a list of evaluator models; pin the id", ci_gate="poll the job, parse *_output.jsonl from S3, apply your thresholds",
            hitl="human evaluation jobs through a private work team",
            best_for="neutral second-opinion judge for answers produced anywhere (BYOI); RAG citation metrics",
            watch_out="asynchronous; 1,000 prompts and 4 KB per prompt; no agent or trajectory evaluation (use AgentCore)",
            install="pip install boto3", run="python create_evaluation_job.py",
            metric_map={"judge.correctness": "Builtin.Correctness", "judge.completeness": "Builtin.Completeness", "judge.faithfulness": "Builtin.Faithfulness",
                        "judge.relevance": "Builtin.Relevance", "judge.instruction_following": "Builtin.FollowingInstructions",
                        "judge.context_relevance": "Builtin.ContextRelevance", "recall_at_k": "Builtin.ContextCoverage (LLM)",
                        "citation_precision": "Builtin.CitationPrecision"}),
    Adapter("azure", "Microsoft Foundry Evaluations", "managed", "Microsoft", ALL, _azure,
            judge_control="quality evaluators use your own deployment; safety evaluators are hosted and fixed",
            ci_gate="poll evals.runs, read result_counts; azd ai eval --fail-on (preview)",
            hitl="human annotation on traces and task-level rubrics (preview)",
            best_for="widest built-in evaluator catalogue, hosted safety evaluators and red teaming, agent evaluators",
            watch_out="many evaluators and all CI wrappers are preview; quality scores are 1-5; hosted safety works best in English",
            install="pip install azure-ai-evaluation azure-ai-projects azure-identity", run="python run_local_eval.py  |  python run_cloud_eval.py",
            metric_map={"judge.faithfulness": "groundedness", "judge.relevance": "relevance", "judge.completeness": "response_completeness",
                        "token_f1": "f1_score", "bleu": "bleu_score", "rouge_l": "rouge_score", "tool_selection": "tool_selection",
                        "tool_args_match": "tool_input_accuracy", "step_efficiency": "task_navigation_efficiency",
                        "judge.goal_success": "task_completion", "judge.instruction_following": "task_adherence", "recall_at_k": "document_retrieval"}),
    Adapter("vertex", "Google Cloud Gen AI evals", "managed", "Google", {"model", "agent", "multi_agent"}, _vertex,
            judge_control="managed metrics use fixed Gemini judges (version-pinnable); custom LLMMetric can change the judge",
            ci_gate="read summary_metrics mean_score / pass_rate; agents-cli --fail-under",
            hitl="evaluate_autorater compares a judge with human labels (balanced accuracy, F1, confusion matrix)",
            best_for="adaptive rubric metrics, versioned managed metrics, ADK / Agent Runtime agents",
            watch_out="no managed retrieval metric; managed judging only in US / EU / global; recommended client is preview",
            install='pip install "google-cloud-aiplatform[evaluation]"', run="python run_genai_eval.py",
            metric_map={"judge.correctness": "FINAL_RESPONSE_MATCH", "judge.faithfulness": "GROUNDING", "judge.rubric": "GENERAL_QUALITY",
                        "judge.instruction_following": "INSTRUCTION_FOLLOWING", "exact_match": "exact_match", "bleu": "bleu", "rouge_l": "rouge_l",
                        "tool_selection": "tool_name_match", "tool_args_match": "tool_parameter_kv_match", "judge.goal_success": "FINAL_RESPONSE_QUALITY"}),
]}
