"""Run real Strands agents with a scripted (offline) model and dump the spans the SDK emits."""
import json, os, sys
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.resources import Resource

exp = InMemorySpanExporter()
tp = TracerProvider(resource=Resource.create({"service.name": "support-agents"}))
tp.add_span_processor(SimpleSpanProcessor(exp))
trace.set_tracer_provider(tp)

from strands import Agent, tool
from strands.models import Model


class Scripted(Model):
    def __init__(self, steps): self.steps, self.i = steps, 0
    def update_config(self, **kw): pass
    def get_config(self): return {"model_id": "scripted-1"}
    async def structured_output(self, *a, **k):
        if False: yield {}
    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        step = self.steps[min(self.i, len(self.steps) - 1)]; self.i += 1
        yield {"messageStart": {"role": "assistant"}}
        if "tool" in step:
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"tu_{self.i}", "name": step["tool"]}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(step["args"], ensure_ascii=False)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": step["text"]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 120, "outputTokens": 30, "totalTokens": 150}, "metrics": {"latencyMs": 5}}}


@tool
def lookup_invoice(customer: str) -> str:
    """Look up the latest invoice of a customer."""
    return json.dumps({"invoice": "INV-9", "charged_twice": True})

@tool
def refund(invoice: str) -> str:
    """Refund an invoice."""
    return json.dumps({"status": "refunded", "invoice": invoice})

@tool
def billing_agent(request: str) -> str:
    """Hand a billing request to the billing specialist."""
    a = Agent(name="billing_agent", model=Scripted([
        {"tool": "lookup_invoice", "args": {"customer": "C-01"}},
        {"tool": "refund", "args": {"invoice": "INV-9"}},
        {"text": "已確認重複扣款，INV-9 的退款已送出。"}]), tools=[lookup_invoice, refund], callback_handler=None)
    return str(a(request))

for _ in range(int(os.environ.get("N", "1"))):
    router = Agent(name="router", model=Scripted([
        {"tool": "billing_agent", "args": {"request": "重複扣款，請退款"}},
        {"text": "已為您處理：重複扣款的退款已送出，3 到 5 個工作天入帳。"}]), tools=[billing_agent], callback_handler=None,
        trace_attributes={"aief.case_id": "ma-01"} if os.environ.get("TAG") else None)
    router("我被重複扣款，請幫我退款。")

spans = exp.get_finished_spans()
out = sys.argv[1]
with open(out + ".sdk.json", "w") as f:              # what ConsoleSpanExporter prints
    for s in spans: f.write(s.to_json() + "\n")
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from google.protobuf.json_format import MessageToJson
with open(out + ".otlp.json", "w") as f:             # OTLP request, protobuf JSON mapping
    f.write(MessageToJson(encode_spans(spans)))
print(len(spans), "spans")
