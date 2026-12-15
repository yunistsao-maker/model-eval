"""The three-cloud baseline under benchmarks/csp-baseline: the committed files match the source rows and keep their shape."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "benchmarks" / "csp-baseline"


def _build():
    spec = importlib.util.spec_from_file_location("csp_baseline_build", ROOT / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_ten_datasets_of_thirty_with_twenty_chinese_and_ten_english():
    build = _build()
    assert len(build.DATASETS) == 10
    for name, _, make in build.DATASETS:
        rows = make()
        assert [r["lang"] for r in rows] == ["zh-TW"] * 20 + ["en"] * 10, name
        assert len({r["id"] for r in rows}) == 30, name
        assert all(r["reference"] and r["response"] for r in rows), name
        assert 6 <= sum(bool(r["defect"]) for r in rows) <= 12, name


def test_committed_files_match_the_source_rows():
    build = _build()
    for name, _, make in build.DATASETS:
        rows, d = make(), ROOT / "datasets" / name
        assert _jsonl(d / "cases.jsonl") == [build.case_of(r) for r in rows], f"{name}: run build.py"
        assert _jsonl(d / "runs.controlled.jsonl") == [build.run_of(r) for r in rows], f"{name}: run build.py"
        key = _jsonl(d / "answer_key.jsonl")
        assert [k["expected_verdict"] for k in key] == ["fail" if r["defect"] else "pass" for r in rows], name


def test_cloud_files_have_the_documented_keys():
    d = ROOT / "datasets"
    for name in ("01-classification-binary", "05-qa-open", "08-generation-open"):
        assert set(_jsonl(d / name / "aws/prompts.jsonl")[0]) == {"prompt", "referenceResponse", "category"}
        byoi = _jsonl(d / name / "aws/byoi.jsonl")[0]
        assert set(byoi["modelResponses"][0]) == {"response", "modelIdentifier"}
        assert {"query", "response", "ground_truth"} <= set(_jsonl(d / name / "azure/byoi.jsonl")[0])
        assert "response" not in _jsonl(d / name / "azure/prompts.jsonl")[0]
        assert set(_jsonl(d / name / "gcp/byoi.jsonl")[0]) == {"prompt", "response", "reference"}
    turn = _jsonl(d / "09-rag/aws/byoi.jsonl")[0]["conversationTurns"][0]
    assert set(turn) == {"prompt", "referenceResponses", "referenceContexts", "output"}
    assert set(turn["output"]) == {"text", "modelIdentifier", "knowledgeBaseIdentifier", "retrievedPassages"}
    assert "referenceContexts" not in _jsonl(d / "09-rag/aws/byoi.jsonl")[17]["conversationTurns"][0]      # unanswerable: no expected passage
    scenarios = json.loads((d / "10-agent/aws/agentcore_dataset.json").read_text(encoding="utf-8"))["scenarios"]
    assert len(scenarios) == 30 and all(s["expected_trajectory"] and s["turns"][0]["expected_response"] for s in scenarios)
    agent = _jsonl(d / "10-agent/azure/byoi.jsonl")[0]
    assert agent["response"][0]["content"][0]["type"] == "tool_call" and agent["response"][-1]["role"] == "assistant"
    assert agent["expected_actions"] == ["get_ticket"] and len(agent["tool_definitions"]) == 6
    assert agent["actions"][0]["content"][0] == agent["tool_calls"][0] == {"type": "tool_call", "tool_call_id": "call_1", "name": "get_ticket",
                                                                            "arguments": {"ticket_id": "INC-2041"}}
    g = _jsonl(d / "10-agent/gcp/byoi.jsonl")[0]
    assert g["reference_trajectory"] == [{"tool_name": "get_ticket", "tool_input": {"ticket_id": "INC-2041"}}]
    assert "function_call" in g["intermediate_events"][0]["content"]["parts"][0]


def test_local_metrics_agree_with_the_answer_key_on_the_closed_tasks():
    from aief.runner import execute
    from aief.schema import load_runs
    from aief.spec import load_taskspec

    decisive = {"01-classification-binary": ["regex_extract_match"], "02-classification-multiclass": ["label_match"],
                "03-extraction-structured": ["json_valid", "json_field_f1"], "04-qa-closed": ["contains_required"]}
    for name, metrics in decisive.items():
        d = ROOT / "datasets" / name
        out = execute(load_taskspec(str(d / "taskspec.yaml")), runs=load_runs(str(d / "runs.controlled.jsonl")), with_judges=False)
        passed = {}
        for r in out.results:
            if r.metric in metrics:
                passed[r.case_id] = passed.get(r.case_id, True) and bool(r.passed)
        key = {k["id"]: k["expected_verdict"] == "pass" for k in _jsonl(d / "answer_key.jsonl")}
        assert passed == key, name


def test_agentcore_sessions_replay_the_controlled_runs():
    build = _build()
    rows = build.records_agent()
    sessions = _jsonl(ROOT / "datasets/10-agent/aws/byoi_sessions.jsonl")
    assert [x["scenario_id"] for x in sessions] == [r["id"] for r in rows]
    for r, x in zip(rows, sessions):
        spans = [d for d in x["sessionSpans"] if "body" not in d]
        assert {d["traceId"] for d in x["sessionSpans"]} == {x["traceId"]}, r["id"]
        assert all(d["attributes"].get("session.id") == x["sessionId"] for d in spans), r["id"]
        called = [d["attributes"]["gen_ai.tool.name"] for d in sorted(spans, key=lambda d: d["startTimeUnixNano"])
                  if d["attributes"].get("gen_ai.operation.name") == "execute_tool"]
        assert called == [c["name"] for c in r["calls"]], f"{r['id']}: run tools/make_agentcore_sessions.py"
        assert json.dumps(r["response"], ensure_ascii=False)[1:-1] in json.dumps(x["sessionSpans"], ensure_ascii=False).replace("\\\\", "\\"), r["id"]
        trace_ref, session_ref = x["evaluationReferenceInputs"]
        assert trace_ref["expectedResponse"]["text"] == r["reference"]
        assert session_ref["expectedTrajectory"]["toolNames"] == [c["name"] for c in r["expected_calls"]]
