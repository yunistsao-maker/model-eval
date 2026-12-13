"""How the traces in this folder were made: real Strands Agents runs with a scripted model.

Nothing here calls a model service. A scripted stand-in replays fixed tool calls and answers, so the
spans are exactly what the Strands SDK emits, and the content is invented.

    pip install strands-agents opentelemetry-sdk opentelemetry-exporter-otlp-proto-common
    OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental python emit_strands.py latest strands-latest.otlp.jsonl
    python emit_strands.py default strands-default.otlp.jsonl

The line to copy into your own agent is `trace_attributes={"aief.case_id": case_id}`: it puts the
golden case id on the spans, which is how `aief import` knows which case a trace answers.
"""
import base64
import json
import sys

from google.protobuf.json_format import MessageToDict
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

exporter = InMemorySpanExporter()
provider = TracerProvider(resource=Resource.create({"service.name": "support-agents"}))
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)

from strands import Agent, tool  # noqa: E402  (after the tracer provider is set)
from strands.models import Model  # noqa: E402


class Scripted(Model):
    """Replays a fixed list of steps: {"tool": name, "args": {...}} or {"text": "..."}."""

    def __init__(self, steps):
        self.steps, self.i = steps, 0

    def update_config(self, **kw):
        pass

    def get_config(self):
        return {"model_id": "scripted"}

    async def structured_output(self, *a, **k):
        if False:
            yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        yield {"messageStart": {"role": "assistant"}}
        if "tool" in step:
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"tu_{self.i}", "name": step["tool"]}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(step["args"], ensure_ascii=False)}}}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": step["text"]}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if "tool" in step else "end_turn"}}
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
def search_kb(query: str) -> str:
    """Search the help centre."""
    return json.dumps({"article": "KB-12", "title": "App 閃退的排除步驟"}, ensure_ascii=False)


@tool
def update_email(customer: str) -> str:
    """Start an email change for a customer."""
    return json.dumps({"status": "verification_sent"})


@tool
def get_pricing(plan: str) -> str:
    """Price list lookup."""
    return json.dumps({"plan": plan, "price": "contact sales"})


def specialist(name, steps, tools):
    @tool(name=name, description=f"Hand the request to {name}.")
    def run(request: str) -> str:
        return str(Agent(name=name, model=Scripted(steps), tools=tools, callback_handler=None)(request))
    return run


def ask(question, router_steps, specialists, case_id=None):
    Agent(name="router", model=Scripted(router_steps), tools=specialists, callback_handler=None,
          trace_attributes={"aief.case_id": case_id} if case_id else None)(question)


billing = specialist("billing_agent", [{"tool": "lookup_invoice", "args": {"customer": "C-01"}}, {"tool": "refund", "args": {"invoice": "INV-9"}},
                                       {"text": "已確認重複扣款，INV-9 的退款已送出。"}], [lookup_invoice, refund])
tech = specialist("tech_agent", [{"tool": "search_kb", "args": {"query": "App 閃退"}}, {"text": "請先更新到最新版，再清除快取。"}], [search_kb])
account = specialist("account_agent", [{"tool": "update_email", "args": {"customer": "C-02"}}, {"text": "已寄出信箱變更的驗證信。"}], [update_email])
sales = specialist("sales_agent", [{"tool": "get_pricing", "args": {"plan": "enterprise"}}, {"text": "企業方案採報價制。"}], [get_pricing])

mode, out = sys.argv[1], sys.argv[2]
if mode == "latest":          # tagged with the golden case id
    ask("我被重複扣款，請幫我退款。", [{"tool": "billing_agent", "args": {"request": "重複扣款，請退款"}},
                                    {"text": "已為您處理：重複扣款的退款已送出，3 到 5 個工作天入帳。"}], [billing], "ma-01")
    ask("App 一直閃退，而且我想順便改信箱。", [{"tool": "tech_agent", "args": {"request": "App 閃退"}}, {"tool": "account_agent", "args": {"request": "改信箱"}},
                                            {"text": "閃退請先更新 App 並清除快取；信箱變更的驗證信已寄出。"}], [tech, account], "ma-02")
else:                         # untagged, the way production traffic arrives
    ask("請問企業方案多少錢？", [{"tool": "sales_agent", "args": {"request": "企業方案價格"}}, {"text": "企業方案採報價制，業務會與您聯繫。"}], [sales])
    ask("可以開立三聯式發票嗎？", [{"tool": "billing_agent", "args": {"request": "三聯式發票"}}, {"text": "可以，請在結帳頁填寫統一編號。"}], [billing])


def hex_ids(node):
    """protobuf's JSON mapping writes ids as base64; OTLP/JSON wants hex."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("traceId", "spanId", "parentSpanId") and isinstance(v, str):
                node[k] = base64.b64decode(v).hex()
            else:
                hex_ids(v)
    elif isinstance(node, list):
        for v in node:
            hex_ids(v)
    return node


by_trace = {}
for s in exporter.get_finished_spans():
    by_trace.setdefault(s.context.trace_id, []).append(s)
with open(out, "w", encoding="utf-8") as f:
    for spans in by_trace.values():     # one export request per line, like the Collector's file exporter
        f.write(json.dumps(hex_ids(MessageToDict(encode_spans(spans))), ensure_ascii=False) + "\n")
print(f"{sum(map(len, by_trace.values()))} spans in {len(by_trace)} traces -> {out}")
