"""OTel traces -> runs. Fixtures in examples/otel are real Strands Agents spans (scripted model); the rest are built to the spec."""
import base64
import json
from pathlib import Path

from aief.cli import main
from aief.importers.otel import import_traces, iter_json, read_spans
from aief.schema import load_cases, load_runs, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "otel"
TRIAGE = ROOT / "usecases" / "multi-agent-triage"


# ---------- helpers: build OTLP/JSON the way the spec describes it ------------------------------

def any_value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, list):
        return {"arrayValue": {"values": [any_value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": [{"key": k, "value": any_value(x)} for k, x in v.items()]}}
    return {"stringValue": str(v)}


def span(trace, sid, parent, name, start, end, attrs, error=None, events=()):
    return {"traceId": f"{trace:032x}", "spanId": f"{sid:016x}", "parentSpanId": f"{parent:016x}" if parent else "", "name": name,
            "startTimeUnixNano": str(start * 1_000_000), "endTimeUnixNano": str(end * 1_000_000),
            "attributes": [{"key": k, "value": any_value(v)} for k, v in attrs.items()],
            "events": [{"name": n, "attributes": [{"key": k, "value": any_value(v)} for k, v in a.items()]} for n, a in events],
            "status": {"code": 2, "message": error} if error else {}}


def otlp(spans, resource=None):
    return {"resourceSpans": [{"resource": {"attributes": [{"key": k, "value": any_value(v)} for k, v in (resource or {"service.name": "svc"}).items()]},
                               "scopeSpans": [{"spans": spans}]}]}


def write(tmp_path, obj, name="t.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def user(text):
    return [{"role": "user", "parts": [{"type": "text", "content": text}]}]


def assistant(text):
    return [{"role": "assistant", "parts": [{"type": "text", "content": text}], "finish_reason": "stop"}]


def rag_agent_trace(trace=1, case_id=None, question="退貨期限是幾天？", answer="收到商品後 7 天內可以退貨。"):
    """One agent: retrieval, a tool call, a skill load, structured (not stringified) content on span attributes."""
    extra = {"aief.case_id": case_id} if case_id else {}
    return [
        span(trace, 1, 0, "invoke_agent helpdesk", 0, 900, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "helpdesk", "gen_ai.agent.version": "3",
                                                             "gen_ai.agent.invocation.root": True, "gen_ai.input.messages": user(question),
                                                             "gen_ai.output.messages": assistant(answer), "gen_ai.usage.input_tokens": 999, **extra}),
        span(trace, 2, 1, "retrieval kb", 10, 60, {"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.query.text": question,
                                                   "gen_ai.retrieval.documents": [{"id": "kb-7", "score": 0.91, "content": "退貨：收到商品後 7 天內。"},
                                                                                  {"id": "kb-2", "score": 0.55}]}),
        span(trace, 3, 1, "execute_tool load_skill returns", 70, 80, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "load_skill", "gen_ai.skill.name": "returns"}),
        span(trace, 4, 1, "chat m", 100, 300, {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m", "gen_ai.usage.input_tokens": 200, "gen_ai.usage.output_tokens": 20}),
        span(trace, 5, 1, "execute_tool get_order", 310, 400, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_order",
                                                               "gen_ai.tool.call.arguments": {"order": "A-1"}, "gen_ai.tool.call.result": {"status": "delivered"}}),
        span(trace, 6, 1, "chat m", 410, 880, {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m", "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 40}),
    ]


# ---------- real Strands Agents spans -------------------------------------------------------------

def test_strands_latest_conventions_match_the_golden_cases():
    rep = import_traces([EX / "strands-latest.otlp.jsonl"], cases=load_cases(TRIAGE / "cases.jsonl"))
    runs = {r.case_id: r for r in rep.runs}
    assert set(runs) == {"ma-01", "ma-02"} and rep.by_attribute == 2 and not rep.unmatched
    r = runs["ma-01"]
    assert r.handoffs == ["router", "billing_agent"]
    assert [(t.name, t.agent, t.args) for t in r.tool_calls] == [("lookup_invoice", "billing_agent", {"customer": "C-01"}), ("refund", "billing_agent", {"invoice": "INV-9"})]
    assert r.tool_calls[0].result == {"invoice": "INV-9", "charged_twice": True}
    assert "退款" in r.output and r.system == "router" and len(r.trace_id) == 32
    assert (r.usage.input_tokens, r.usage.output_tokens) == (600, 150)      # five model calls, not agent totals on top
    assert runs["ma-02"].handoffs == ["router", "tech_agent", "account_agent"]


def test_strands_default_events_match_by_input_and_leave_the_rest_unmatched():
    rep = import_traces([EX / "strands-default.otlp.jsonl"], cases=load_cases(TRIAGE / "cases.jsonl"), emit_cases=True, usecase="triage")
    assert rep.by_input == 1 and len(rep.unmatched) == 1
    matched = next(r for r in rep.runs if r.case_id == "ma-03")
    assert matched.handoffs == ["router", "sales_agent"] and matched.tool_calls[0].name == "get_pricing" and "企業方案" in matched.output
    draft = rep.draft_cases[0]
    assert draft["input"] == "可以開立三聯式發票嗎？" and draft["meta"]["status"] == "draft" and "reference" not in draft
    assert any(r.case_id == draft["id"] for r in rep.runs)


def test_agent_exposed_as_a_tool_is_a_handoff_unless_asked():
    plain = import_traces([EX / "strands-latest.otlp.jsonl"]).runs[0]
    kept = import_traces([EX / "strands-latest.otlp.jsonl"], keep_control_tools=True).runs[0]
    assert "billing_agent" not in [t.name for t in plain.tool_calls]
    assert kept.tool_calls[0].name == "billing_agent" and kept.tool_calls[0].agent == "router"


# ---------- spans built to the GenAI conventions ----------------------------------------------------

def test_structured_content_on_span_attributes(tmp_path):
    r = import_traces([write(tmp_path, otlp(rag_agent_trace(case_id="kb-1")))]).runs[0]
    assert r.case_id == "kb-1" and r.output == "收到商品後 7 天內可以退貨。" and r.system == "helpdesk@3"
    assert [(d.doc_id, d.score, d.text) for d in r.retrieved] == [("kb-7", 0.91, "退貨：收到商品後 7 天內。"), ("kb-2", 0.55, "")]
    assert [(t.name, t.args, t.result) for t in r.tool_calls] == [("get_order", {"order": "A-1"}, {"status": "delivered"})]
    assert r.skills_loaded == ["returns"] and r.handoffs == ["helpdesk"]
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.latency_ms) == (500, 60, 900.0)


def test_transfer_attributes_and_failed_tool(tmp_path):
    spans = [
        span(2, 1, 0, "invoke_agent router", 0, 500, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "router"}),
        span(2, 2, 1, "execute_tool transfer", 10, 20, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "transfer",
                                                         "gen_ai.transfer.target.name": "billing_agent", "gen_ai.transfer.mode": "pass_control"}),
        span(2, 3, 1, "execute_tool refund", 30, 90, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "refund", "gen_ai.agent.name": "billing_agent",
                                                      "error.type": "timeout"}, error="gateway timed out"),
    ]
    r = import_traces([write(tmp_path, otlp(spans))]).runs[0]
    assert r.handoffs == ["router", "billing_agent"]
    assert [(t.name, t.agent, t.error) for t in r.tool_calls] == [("refund", "billing_agent", "timeout")]


def test_trace_without_content_still_gives_trajectory_and_says_why(tmp_path):
    spans = [
        span(3, 1, 0, "chat m", 0, 100, {"gen_ai.operation.name": "chat", "gen_ai.response.model": "m-2", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}),
        span(3, 2, 0, "execute_tool search", 110, 150, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search"}),
    ]
    rep = import_traces([write(tmp_path, otlp(spans))])
    r = rep.runs[0]
    assert r.output == "" and r.tool_calls[0].name == "search" and r.system == "m-2" and r.case_id.startswith("trace-")
    assert "no output: content was not recorded on the spans" in rep.notes
    assert "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT" in rep.markdown()


def test_tool_calls_fall_back_to_model_output_when_there_are_no_tool_spans(tmp_path):
    out = [{"role": "assistant", "parts": [{"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Taipei"}}]}]
    spans = [span(4, 1, 0, "chat m", 0, 100, {"gen_ai.operation.name": "chat", "gen_ai.input.messages": json.dumps(user("天氣？")), "gen_ai.output.messages": json.dumps(out)}),
             span(4, 2, 0, "chat m", 200, 300, {"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps(assistant("晴天"))})]
    rep = import_traces([write(tmp_path, otlp(spans))])
    r = rep.runs[0]
    assert [(t.name, t.args) for t in r.tool_calls] == [("get_weather", {"city": "Taipei"})] and r.output == "晴天"
    assert any("no execute_tool spans" in n for n in rep.notes)


def test_openinference_spans(tmp_path):
    spans = [
        span(5, 1, 0, "agent", 0, 500, {"openinference.span.kind": "AGENT", "agent.name": "helper", "input.value": "退貨期限？",
                                        "output.value": json.dumps({"answer": "7 天"}, ensure_ascii=False), "output.mime_type": "application/json"}),
        span(5, 2, 1, "retrieve", 10, 50, {"openinference.span.kind": "RETRIEVER", "retrieval.documents.0.document.id": "d1", "retrieval.documents.0.document.content": "七天內",
                                           "retrieval.documents.0.document.score": 0.8, "retrieval.documents.1.document.id": "d2"}),
        span(5, 3, 1, "llm", 60, 200, {"openinference.span.kind": "LLM", "llm.model_name": "m", "llm.token_count.prompt": 50, "llm.token_count.completion": 7}),
        span(5, 4, 1, "tool", 210, 260, {"openinference.span.kind": "TOOL", "tool.name": "lookup", "input.value": '{"sku": "X"}', "output.value": "in stock"}),
    ]
    r = import_traces([write(tmp_path, otlp(spans))]).runs[0]
    assert r.output == "7 天" and [d.doc_id for d in r.retrieved] == ["d1", "d2"] and r.retrieved[0].text == "七天內"
    assert [(t.name, t.args, t.result, t.agent) for t in r.tool_calls] == [("lookup", {"sku": "X"}, "in stock", "helper")]
    assert (r.usage.input_tokens, r.usage.output_tokens) == (50, 7)


# ---------- matching, trials, file handling -----------------------------------------------------------

def test_same_case_twice_becomes_two_trials_in_time_order(tmp_path):
    later = [dict(s, startTimeUnixNano=str(int(s["startTimeUnixNano"]) + 10**12), endTimeUnixNano=str(int(s["endTimeUnixNano"]) + 10**12))
             for s in rag_agent_trace(trace=8, case_id="kb-1", answer="第二次")]
    rep = import_traces([write(tmp_path, otlp(later + rag_agent_trace(trace=7, case_id="kb-1", answer="第一次")))])
    assert [(r.trial, r.output) for r in rep.runs] == [(0, "第一次"), (1, "第二次")]


def test_case_id_not_in_the_dataset_and_ambiguous_input(tmp_path):
    cases = load_cases(TRIAGE / "cases.jsonl")
    twin = cases[0].model_copy(update={"id": "ma-01-copy"})
    spans = rag_agent_trace(trace=9, case_id="nope", question=cases[0].input)
    rep = import_traces([write(tmp_path, otlp(spans))], cases=cases)
    assert rep.runs[0].case_id == "ma-01" and rep.by_input == 1            # unknown id on the span: fall back to the input text
    rep = import_traces([write(tmp_path, otlp(spans))], cases=[*cases, twin])
    assert rep.ambiguous_inputs == 1 and rep.unmatched and rep.unknown_case_ids == ["nope"]


def test_reads_jsonl_sdk_json_base64_ids_and_ignores_a_second_copy(tmp_path):
    spans = rag_agent_trace(trace=10)
    a = write(tmp_path, otlp(spans[:3]), "a.jsonl")
    a.write_text(a.read_text() + "\n" + json.dumps(otlp(spans[3:])) + "\n" + json.dumps(otlp(spans[3:])) + "\n")
    got, bad, orphans = read_spans([a])
    assert len(got) == 6 and bad == 0 and orphans == 0
    b64 = json.loads(json.dumps(otlp(spans)))
    for s in b64["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        for k in ("traceId", "spanId", "parentSpanId"):
            s[k] = base64.b64encode(bytes.fromhex(s[k])).decode() if s[k] else ""
    assert import_traces([write(tmp_path, b64, "b.json")]).runs[0].trace_id == f"{10:032x}"
    sdk = ('{"name": "chat m", "context": {"trace_id": "0x%032x", "span_id": "0x%016x"}, "parent_id": null,\n "start_time": "2026-01-01T00:00:00.000000Z", '
           '"end_time": "2026-01-01T00:00:01.500000Z", "status": {"status_code": "OK"},\n "attributes": {"gen_ai.operation.name": "chat"},\n '
           '"events": [{"name": "gen_ai.choice", "attributes": {"message": "[{\\"text\\": \\"hi\\"}]"}}], "resource": {"attributes": {"service.name": "s"}}}\n') % (11, 1)
    p = tmp_path / "sdk.json"
    p.write_text(sdk + sdk.replace("%016x" % 1, "%016x" % 2), encoding="utf-8")    # pretty-printed objects back to back
    assert len(list(iter_json(p.read_text()))) == 2
    r = import_traces([p]).runs[0]
    assert r.output == "hi" and r.usage.latency_ms == 1500.0 and r.system == "s"


def test_plain_http_spans_are_reported_not_guessed(tmp_path):
    rep = import_traces([write(tmp_path, otlp([span(12, 1, 0, "GET /health", 0, 5, {"http.request.method": "GET"})]))])
    assert rep.genai_spans == 0 and "No span carries" in rep.markdown()


def test_draft_case_with_contact_details_is_flagged(tmp_path):
    rep = import_traces([write(tmp_path, otlp(rag_agent_trace(trace=13, question="請寄到 someone@example.com")))], emit_cases=True)
    assert rep.flagged and rep.draft_cases[0]["meta"]["flags"] == ["email"]


def test_cli_import_then_run(tmp_path, capsys):
    out = tmp_path / "otel" / "runs.jsonl"
    drafts = tmp_path / "cases.draft.jsonl"
    assert main(["import", str(EX), "--cases", str(TRIAGE / "cases.jsonl"), "--out", str(out), "--emit-cases", str(drafts), "--usecase", "triage"]) == 0
    assert len(load_runs(out)) == 4 and len(read_jsonl(drafts)) == 1 and (out.parent / "import_report.md").exists()
    assert main(["import", str(EX), "--cases", str(TRIAGE / "cases.jsonl"), "--out", str(out), "--emit-cases", str(drafts), "--usecase", "triage"]) == 0
    assert len(read_jsonl(drafts)) == 1                                       # importing again does not duplicate the draft
    capsys.readouterr()
    code = main(["run", str(TRIAGE / "taskspec.yaml"), "--runs", str(out), "--no-judges", "--only-with-runs", "--out", str(tmp_path / "eval")])
    printed = capsys.readouterr().out
    assert code == 0 and "scoring 3 of 6 cases" in printed and "run_ok" not in printed
    assert main(["import", str(tmp_path / "missing.json")]) == 1


# ---------- other frameworks: real spans in tests/fixtures/otel (see its README) ----------------------

FX = ROOT / "tests" / "fixtures" / "otel"
EXPECTED_TOOLS = [("lookup_invoice", "billing_agent", {"customer": "C-01"}, {"invoice": "INV-9", "charged_twice": True}),
                  ("refund", "billing_agent", {"invoice": "INV-9"}, {"status": "refunded", "invoice": "INV-9"})]


def one(*names, **kw):
    rep = import_traces([FX / n for n in names], **kw)
    assert len(rep.runs) == 1
    return rep.runs[0], rep


def same_story(run, tokens=(480, 120)):
    assert run.handoffs == ["router", "billing_agent"]
    assert [(t.name, t.agent, t.args, t.result) for t in run.tool_calls] == EXPECTED_TOOLS
    assert run.output.startswith("已確認重複扣款") or run.output.startswith("已為您處理")
    assert (run.usage.input_tokens, run.usage.output_tokens) == tokens and run.error is None


def test_google_adk():
    run, rep = one("adk.otlp.jsonl")
    same_story(run)
    assert run.system == "router"
    bare, rep = one("adk-no-content.otlp.jsonl")          # ADK records no content unless asked
    assert bare.handoffs == ["router", "billing_agent"] and [t.name for t in bare.tool_calls] == ["lookup_invoice", "refund"]
    assert bare.output == "" and "no output: content was not recorded on the spans" in rep.notes
    kept, _ = one("adk.otlp.jsonl", keep_control_tools=True)
    assert kept.tool_calls[0].name == "transfer_to_agent"


def test_langgraph_with_openinference():
    run, rep = one("langgraph-openinference.otlp.jsonl", cases=load_cases(TRIAGE / "cases.jsonl"))
    same_story(run)
    assert run.case_id == "ma-01" and rep.by_input == 1    # the user's message is read out of the graph's message state


def test_langgraph_with_openllmetry():
    run, rep = one("langgraph-openllmetry.otlp.jsonl")
    same_story(run)
    assert rep.setup_traces == 2 and run.system == "support"   # create_agent traces are not runs; the graph is not a hand-off


def test_agentcore_content_split_from_spans():
    bare, rep = one("agentcore-split.spans.otlp.json")
    assert bare.output == "" and [t.args for t in bare.tool_calls] == [{}, {}] and bare.handoffs == ["router", "billing_agent"]
    run, rep = one("agentcore-split.spans.otlp.json", "agentcore-split.records.otlp.json")
    same_story(run, tokens=(600, 150))
    assert rep.orphan_records == 0
    rep = import_traces([FX / "agentcore-split.records.otlp.json"])
    assert not rep.runs and rep.orphan_records == 15 and "export the spans as well" in rep.markdown()


def test_cloudwatch_record_layout(tmp_path):
    """Flat records as AWS documents them, inside the two CloudWatch Logs download wrappers. Layout from the docs, not from an account."""
    def plain(v):
        return v.get("stringValue", v.get("boolValue", int(v["intValue"]) if "intValue" in v else v.get("doubleValue"))) if isinstance(v, dict) else v
    spans = json.loads((FX / "agentcore-split.spans.otlp.json").read_text())["resourceSpans"][0]
    flat = [{"traceId": s["traceId"], "spanId": s["spanId"], "parentSpanId": s.get("parentSpanId", ""), "name": s["name"], "kind": "INTERNAL",
             "startTimeUnixNano": int(s["startTimeUnixNano"]), "endTimeUnixNano": int(s["endTimeUnixNano"]),
             "durationNano": int(s["endTimeUnixNano"]) - int(s["startTimeUnixNano"]), "status": {"code": "OK"},
             "attributes": {a["key"]: plain(a["value"]) for a in s.get("attributes", [])},
             "resource": {"attributes": {"service.name": "support-agents.DEFAULT", "cloud.region": "us-east-1"}}} for s in spans["scopeSpans"][0]["spans"]]
    from aief.importers.otel import _any_value
    logs = json.loads((FX / "agentcore-split.records.otlp.json").read_text())["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    records = [{"traceId": r["traceId"], "spanId": r["spanId"], "timeUnixNano": int(r["timeUnixNano"]), "severityNumber": 9,
                "body": _any_value(r["body"]), "attributes": {"event.name": "strands.telemetry.tracer"}} for r in logs]
    a = tmp_path / "spans.json"            # aws logs filter-log-events
    a.write_text(json.dumps({"events": [{"logStreamName": "default", "timestamp": 1, "message": json.dumps(x, ensure_ascii=False)} for x in flat]}, ensure_ascii=False), encoding="utf-8")
    b = tmp_path / "records.json"          # aws logs get-query-results
    b.write_text(json.dumps({"status": "Complete", "results": [[{"field": "@timestamp", "value": "t"}, {"field": "@message", "value": json.dumps(x, ensure_ascii=False)}] for x in records]},
                            ensure_ascii=False), encoding="utf-8")
    rep = import_traces([a, b])
    same_story(rep.runs[0], tokens=(600, 150))
    assert rep.runs[0].system == "router" and rep.orphan_records == 0


def test_strands_swarm_and_failing_tool():
    run, rep = one("strands-swarm.sdk.json")
    assert run.handoffs == ["router", "billing_agent"] and [t.name for t in run.tool_calls] == ["lookup_invoice"] and run.output == "退款已送出。"
    assert any("finished last" in n for n in rep.notes)
    run, _ = one("strands-tool-error.sdk.json")
    assert run.tool_calls[0].error == "billing system did not answer" and run.output


def test_handoff_tool_patterns(tmp_path):
    spans = [span(20, 1, 0, "invoke_agent a", 0, 90, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "a"}),
             span(20, 2, 1, "execute_tool escalate", 10, 20, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "escalate_to_human"}),
             span(20, 3, 1, "execute_tool transfer_to_b", 30, 40, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "transfer_to_b"})]
    f = write(tmp_path, otlp(spans))
    assert [t.name for t in import_traces([f]).runs[0].tool_calls] == ["escalate_to_human"]
    assert import_traces([f], handoff_tools=["escalate_*", "transfer_to_*"]).runs[0].tool_calls == []
