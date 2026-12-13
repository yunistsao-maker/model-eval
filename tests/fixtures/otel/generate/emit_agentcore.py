"""Strands agents behind the AgentCore runtime wrapper, then the AWS distro's own content split (LLOHandler)."""
import json, os, sys, base64
sys.argv = [sys.argv[0], "x"] + sys.argv[1:]
src = open("emit_strands.py").read().split("for _ in range")[0]
exec(src)                                    # tracer provider `tp`, exporter `exp`, Scripted, tools, billing_agent tool

from bedrock_agentcore import BedrockAgentCoreApp
from starlette.testclient import TestClient
app = BedrockAgentCoreApp()

@app.entrypoint
def invoke(payload):
    router = Agent(name="router", model=Scripted([{"tool": "billing_agent", "args": {"request": "重複扣款，請退款"}},
                                                  {"text": "已為您處理：重複扣款的退款已送出，3 到 5 個工作天入帳。"}]), tools=[billing_agent], callback_handler=None)
    return {"result": str(router(payload["prompt"]))}

r = TestClient(app).post("/invocations", json={"prompt": "我被重複扣款，請幫我退款。"}, headers={"X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "sess-0001-0001-0001-0001-000000000001"})
print("HTTP", r.status_code, r.text[:80])
spans = list(exp.get_finished_spans())
print("spans:", [(s.name, s.instrumentation_scope.name) for s in spans][:4], "... total", len(spans))
print("session attrs:", sorted({k for s in spans for k in (s.attributes or {}) if "session" in k}))

# the split the AWS distro applies when AGENT_OBSERVABILITY_ENABLED=true: content leaves the span, goes to a log record
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
try:
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter as MemLogs
except ImportError:
    from opentelemetry.sdk._logs.export import InMemoryLogExporter as MemLogs
from amazon.opentelemetry.distro.llo_handler import LLOHandler
logs = MemLogs(); lp = LoggerProvider(); lp.add_log_record_processor(SimpleLogRecordProcessor(logs))
stripped = LLOHandler(lp).process_spans(spans)
recs = logs.get_finished_logs()
print("log records:", len(recs))
from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
def hexids(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("traceId", "spanId", "parentSpanId") and isinstance(v, str): node[k] = base64.b64decode(v).hex()
            else: hexids(v)
    elif isinstance(node, list):
        for v in node: hexids(v)
    return node
out = sys.argv[2]
with open(out + ".spans.otlp.json", "w") as f: json.dump(hexids(MessageToDict(encode_spans(stripped))), f, ensure_ascii=False)
with open(out + ".logs.otlp.json", "w") as f: json.dump(hexids(MessageToDict(encode_logs(recs))), f, ensure_ascii=False)
d = json.load(open(out + ".logs.otlp.json"))
lr = d["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
print("first log record keys:", list(lr[0]), "| scope:", d["resourceLogs"][0]["scopeLogs"][0].get("scope"))
print(json.dumps(lr[-1], ensure_ascii=False)[:1500])
left = sorted({k for s in stripped for k in (s.attributes or {}) if "message" in k or "tool.call" in k}); print("content attrs left on spans:", left)
print("events left on spans:", sorted({e.name for s in stripped for e in s.events}))
