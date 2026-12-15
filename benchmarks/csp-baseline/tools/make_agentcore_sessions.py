"""Write the AgentCore Evaluations session files for the agent dataset.

AgentCore Evaluations scores OpenTelemetry spans of an agent session. This script replays every controlled agent run
through a real Strands agent whose model is a script (no model, cloud or network call), so the Strands SDK itself
emits the spans. The spans are then converted with the AgentCore SDK's own serializer, the same call that SDK makes
before it sends in-memory spans to the Evaluate API.

    pip install strands-agents bedrock-agentcore opentelemetry-sdk      # not needed for anything else in this repository
    python benchmarks/csp-baseline/tools/make_agentcore_sessions.py

Output: datasets/10-agent/aws/byoi_sessions.jsonl, one line per case:
    scenario_id, sessionId, traceId, sessionSpans (the evaluationInput), evaluationReferenceInputs (the ground truth)
"""
import json
import sys
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "source"))

exporter = InMemorySpanExporter()
provider = TracerProvider(resource=Resource.create({"service.name": "it_service_desk"}))
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)

from bedrock_agentcore.evaluation.span_to_adot_serializer import convert_strands_to_adot  # noqa: E402
from strands import Agent, tool  # noqa: E402
from strands.models import Model  # noqa: E402

import build  # noqa: E402
import systems  # noqa: E402


class Scripted(Model):
    """Replays the recorded tool calls, then the recorded final answer."""

    def __init__(self, steps):
        self.steps, self.i = steps, 0

    def update_config(self, **kw):
        pass

    def get_config(self):
        return {"model_id": build.CONTROLLED}

    async def structured_output(self, *a, **k):
        if False:
            yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        yield {"messageStart": {"role": "assistant"}}
        if "tool" in step:
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"call_{self.i}", "name": step["tool"]}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(step["args"], ensure_ascii=False)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": step["text"]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}, "metrics": {"latencyMs": 0}}}


RESULTS: list = []          # recorded tool results of the case being replayed, in call order


def _next() -> str:
    return json.dumps(RESULTS.pop(0), ensure_ascii=False)


@tool
def get_ticket(ticket_id: str) -> str:
    """Look up a service desk ticket by its id."""
    return _next()


@tool
def create_ticket(title: str, priority: str) -> str:
    """Create a service desk ticket. priority is low, medium or high."""
    return _next()


@tool
def search_kb(query: str) -> str:
    """Search the IT knowledge base for a how-to or troubleshooting article."""
    return _next()


@tool
def reset_password(user_id: str) -> str:
    """Reset a user's password and send a temporary password to their registered email."""
    return _next()


@tool
def get_asset(asset_id: str) -> str:
    """Look up a hardware asset by its asset id."""
    return _next()


@tool
def book_room(room: str, date: str, start: str, hours: float) -> str:
    """Book a meeting room. date is YYYY-MM-DD, start is HH:MM."""
    return _next()


TOOLS = [get_ticket, create_ticket, search_kb, reset_password, get_asset, book_room]


def main() -> None:
    rows = []
    for r in build.records_agent():
        exporter.clear()
        RESULTS[:] = [c["result"] for c in r["calls"]]
        session_id = f"csp-baseline-{r['id']}"
        steps = [{"tool": c["name"], "args": c["args"]} for c in r["calls"]] + [{"text": r["response"]}]
        agent = Agent(name="it_service_desk", model=Scripted(steps), tools=TOOLS, system_prompt=r["system"], callback_handler=None,
                      trace_attributes={"session.id": session_id})
        agent(r["prompt"])
        assert not RESULTS, r["id"]
        spans = exporter.get_finished_spans()
        trace_ids = {format(s.context.trace_id, "032x") for s in spans}
        assert len(trace_ids) == 1, (r["id"], trace_ids)
        trace_id = trace_ids.pop()
        session = {"spanContext": {"sessionId": session_id}}
        rows.append({
            "scenario_id": r["id"], "lang": r["lang"], "sessionId": session_id, "traceId": trace_id,
            "sessionSpans": convert_strands_to_adot(spans),
            "evaluationReferenceInputs": [
                {"context": {"spanContext": {"sessionId": session_id, "traceId": trace_id}}, "expectedResponse": {"text": r["reference"]}},
                {"context": session, "expectedTrajectory": {"toolNames": [c["name"] for c in r["expected_calls"]]},
                 "assertions": [{"text": a} for a in r["case_ref"]["assertions"]]},
            ],
        })
    out = HERE / "datasets" / "10-agent" / "aws" / "byoi_sessions.jsonl"
    build.write_jsonl(out, rows)
    print(f"wrote {out.relative_to(HERE)}: {len(rows)} sessions, {sum(len(x['sessionSpans']) for x in rows)} span and log documents")


if __name__ == "__main__":
    main()
