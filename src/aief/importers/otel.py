"""OpenTelemetry traces -> Run records.

A trace says what the system did, so it becomes a Run (output, tool calls, retrieved documents,
hand-offs, token usage). It never says what was expected: the Case still comes from the golden
dataset, and the importer only has to work out which case each trace belongs to.

Reads
  * OTLP/JSON: {"resourceSpans": [...]}, one document or one per line (the Collector file exporter)
  * span JSON as the OpenTelemetry SDKs print it ({"name", "context": {"trace_id"}, "attributes": {...}})
  * flat span records with attributes as a plain object, the shape AWS documents for the aws/spans log group
  * event records that carry the content of a span separately ({"traceId", "spanId", "body": {"input": ..,
    "output": ..}}, or OTLP {"resourceLogs": ...}): what the AWS distro writes for Bedrock AgentCore when
    content is split from spans. They are joined to their span by trace id and span id.

Understands
  * OpenTelemetry GenAI semantic conventions (gen_ai.*; checked against the
    open-telemetry/semantic-conventions-genai repository, December 2026, status "Development"),
    with content on span attributes or on gen_ai.client.inference.operation.details events
  * the older message events (gen_ai.user.message, gen_ai.choice, ...) that Strands Agents
    still emits unless OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental is set
  * OpenInference (openinference.span.kind, input.value, retrieval.documents.N.document.*)
  * what LangChain/LangGraph instrumentations add on top of either: serialised LangChain messages
    in input/output values, and the graph node a span ran in (langgraph_checkpoint_ns)

Content (messages, tool arguments, documents) is opt-in in both conventions. A trace recorded
without it still yields tool names, hand-offs and usage, but no output to grade.
"""
from __future__ import annotations

import ast
import base64
import fnmatch
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..schema import Case, Retrieved, Run, ToolCall, Usage

DEFAULT_CASE_ATTRS = ("aief.case_id",)
# Tools that only pass control to another agent and carry no gen_ai.transfer.* attribute; * is a wildcard.
# handoff_to_agent is what a Strands Swarm uses (seen in strands-agents 1.69); add others with --handoff-tool.
# transfer_to_agent is ADK's (seen in google-adk 2.16); transfer_to_<agent> is the usual LangGraph hand-off tool name.
DEFAULT_HANDOFF_TOOLS = ("handoff_to_agent", "transfer_to_*")
SETUP_OPS = {"create_agent", "create_memory_store", "delete_memory_store"}      # configuration, not a run
INFERENCE_OPS = {"chat", "generate_content", "text_completion", "realtime_inference"}


# ---------- reading spans ----------------------------------------------------------------

@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_ns: int
    end_ns: int
    attrs: dict[str, Any]
    resource: dict[str, Any] = field(default_factory=dict)
    error: bool = False
    status_message: str = ""
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def op(self) -> str:
        return str(self.attrs.get("gen_ai.operation.name") or "")

    @property
    def oi_kind(self) -> str:
        return str(self.attrs.get("openinference.span.kind") or "").upper()

    @property
    def kind(self) -> str:
        if self.op == "execute_tool" or self.oi_kind == "TOOL" or (self.oi_kind == "AGENT" and self.attrs.get("tool.name")):
            return "tool"                   # the LangChain OpenInference instrumentor labels a tool named *agent* as AGENT
        if self.op == "invoke_agent" or self.oi_kind == "AGENT":
            return "agent"
        if self.op == "retrieval" or self.oi_kind == "RETRIEVER":
            return "retrieval"
        if self.op in INFERENCE_OPS or self.oi_kind == "LLM":
            return "inference"
        return "other"


def iter_json(text: str) -> Iterator[Any]:
    """Every JSON value in the text: one document, one per line, or pretty-printed objects back to back."""
    dec, i, n = json.JSONDecoder(), 0, len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        obj, i = dec.raw_decode(text, i)
        yield obj


def _any_value(v: Any) -> Any:
    """OTLP AnyValue -> plain Python."""
    if not isinstance(v, dict):
        return v
    if "stringValue" in v:
        return v["stringValue"]
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "arrayValue" in v:
        return [_any_value(x) for x in (v["arrayValue"] or {}).get("values", [])]
    if "kvlistValue" in v:
        return {kv.get("key", ""): _any_value(kv.get("value")) for kv in (v["kvlistValue"] or {}).get("values", [])}
    if "bytesValue" in v:
        return v["bytesValue"]
    return v or None                        # already plain (a CloudWatch record body), or an empty AnyValue


def _attrs(a: Any) -> dict[str, Any]:
    if isinstance(a, dict):                 # SDK JSON: already a plain mapping
        return dict(a)
    return {kv.get("key", ""): _any_value(kv.get("value")) for kv in a or [] if isinstance(kv, dict)}


def _hex_id(v: Any, nbytes: int) -> str | None:
    """Ids are hex in OTLP/JSON, 0x-prefixed in SDK JSON, and base64 when protobuf JSON mapping was used."""
    if v in (None, "", 0):
        return None
    s = str(v).strip()
    s = s[2:] if s.lower().startswith("0x") else s
    if len(s) == nbytes * 2 and re.fullmatch(r"[0-9a-fA-F]+", s):
        return None if set(s) == {"0"} else s.lower()
    try:
        raw = base64.b64decode(s, validate=True)
        if len(raw) == nbytes:
            return None if not any(raw) else raw.hex()
    except Exception:
        pass
    return s.lower()


def _ns(v: Any) -> int:
    if v in (None, ""):
        return 0
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v)
    if s.isdigit():
        return int(s)
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        d = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        return int(d.timestamp() * 1_000_000) * 1000
    except ValueError:
        return 0


def _status(st: Any) -> tuple[bool, str]:
    st = st if isinstance(st, dict) else {}
    code = st.get("code", st.get("status_code", ""))
    return (code == 2 or "ERROR" in str(code).upper()), str(st.get("message") or st.get("description") or "")


def _span(d: dict[str, Any], resource: dict[str, Any]) -> Span | None:
    ctx = d.get("context") if isinstance(d.get("context"), dict) else {}
    trace_id = _hex_id(d.get("traceId") or d.get("trace_id") or ctx.get("trace_id"), 16)
    span_id = _hex_id(d.get("spanId") or d.get("span_id") or ctx.get("span_id"), 8)
    if not trace_id or not span_id:
        return None
    error, msg = _status(d.get("status"))
    if isinstance(d.get("resource"), dict):
        resource = _attrs(d["resource"].get("attributes"))
    return Span(trace_id=trace_id, span_id=span_id,
                parent_id=_hex_id(d.get("parentSpanId") or d.get("parent_span_id") or d.get("parent_id"), 8),
                name=str(d.get("name") or ""),
                start_ns=_ns(d.get("startTimeUnixNano", d.get("start_time_unix_nano", d.get("start_time")))),
                end_ns=_ns(d.get("endTimeUnixNano", d.get("end_time_unix_nano", d.get("end_time")))),
                attrs=_attrs(d.get("attributes")), resource=resource, error=error, status_message=msg,
                events=[(str(e.get("name") or ""), _attrs(e.get("attributes"))) for e in d.get("events") or [] if isinstance(e, dict)])


@dataclass
class Record:
    """Content recorded beside a span instead of on it."""
    trace_id: str
    span_id: str
    body: dict[str, Any]


def _record(d: dict[str, Any]) -> Record | None:
    body = d.get("body")
    if isinstance(body, dict) and set(body) & {"kvlistValue", "stringValue", "arrayValue"}:      # OTLP AnyValue; CloudWatch records hold plain JSON
        body = _any_value(body)
    trace_id, span_id = _hex_id(d.get("traceId") or d.get("trace_id"), 16), _hex_id(d.get("spanId") or d.get("span_id"), 8)
    return Record(trace_id, span_id, body) if isinstance(body, dict) and trace_id and span_id else None


def spans_from(obj: Any) -> tuple[list[Span | Record], int]:
    """(spans and event records, number of objects that were neither)."""
    if isinstance(obj, list):
        out, bad = [], 0
        for x in obj:
            s, b = spans_from(x)
            out += s
            bad += b
        return out, bad
    if not isinstance(obj, dict):
        return [], 1
    rs = obj.get("resourceSpans", obj.get("resource_spans"))
    if isinstance(rs, list):
        out = []
        for r in rs:
            res = _attrs((r.get("resource") or {}).get("attributes"))
            for ss in r.get("scopeSpans", r.get("scope_spans", [])) or []:
                out += [s for s in (_span(x, res) for x in ss.get("spans", []) or []) if s]
        return out, 0
    rl = obj.get("resourceLogs", obj.get("resource_logs"))
    if isinstance(rl, list):
        recs = [_record(x) for r in rl for sl in r.get("scopeLogs", r.get("scope_logs", [])) or [] for x in sl.get("logRecords", sl.get("log_records", [])) or []]
        return [r for r in recs if r], 0
    if isinstance(obj.get("spans"), list):
        return spans_from(obj["spans"])
    # CloudWatch Logs wrappers: filter-log-events / get-log-events ({"events": [{"message": "<json>"}]}) and Logs Insights results
    if isinstance(obj.get("events"), list) and not (obj.get("traceId") or obj.get("trace_id") or obj.get("context")):
        return spans_from([_structured(e.get("message")) for e in obj["events"] if isinstance(e, dict) and isinstance(e.get("message"), str)])
    if isinstance(obj.get("results"), list):
        rows = [f.get("value") for row in obj["results"] if isinstance(row, list) for f in row if isinstance(f, dict) and f.get("field") == "@message"]
        return spans_from([_structured(v) for v in rows if isinstance(v, str)])
    if isinstance(obj.get("@message"), (str, dict)):
        return spans_from(_structured(obj["@message"]))
    if "body" in obj and "name" not in obj:
        r = _record(obj)
        return ([r], 0) if r else ([], 1)
    s = _span(obj, {})
    return ([s], 0) if s else ([], 1)


def _record_events(body: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """An event record's body -> the span events it was made from, so the rest of the importer reads it as usual."""
    roles = {"system": "gen_ai.system.message", "user": "gen_ai.user.message", "assistant": "gen_ai.assistant.message", "tool": "gen_ai.tool.message"}
    events: list[tuple[str, dict[str, Any]]] = []
    for side in ("input", "output"):
        msgs = (body.get(side) or {}).get("messages") if isinstance(body.get(side), dict) else None
        for m in msgs if isinstance(msgs, list) else []:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            payload = c.get("content", c.get("message")) if isinstance(c, dict) else c      # a dict is the original event's attributes
            inner = _structured(payload)
            if isinstance(inner, list) and inner and all(isinstance(x, dict) and "role" in x and "parts" in x for x in inner):
                events.append(("gen_ai.client.inference.operation.details", {f"gen_ai.{side}.messages": inner}))
            elif side == "output":
                events.append(("gen_ai.choice", {"message": payload}))
            else:
                events.append((roles.get(str(m.get("role")), "gen_ai.user.message"), {"content": payload}))
    return events


def read_spans(paths: Iterable[str | Path]) -> tuple[list[Span], int, int]:
    """(spans, objects that were not spans, event records whose span is missing)."""
    items, bad = [], 0
    for p in paths:
        p = Path(p)
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in (".json", ".jsonl", ".ndjson")) if p.is_dir() else [p]
        for f in files:
            try:
                for obj in iter_json(f.read_text(encoding="utf-8-sig")):
                    s, b = spans_from(obj)
                    items += s
                    bad += b
            except json.JSONDecodeError as e:
                raise ValueError(f"{f}: not valid JSON near character {e.pos} ({e.msg})") from e
    uniq: dict[tuple[str, str], Span] = {}
    for s in items:                         # the same export read twice must not double the tool calls
        if isinstance(s, Span):
            uniq.setdefault((s.trace_id, s.span_id), s)
    orphans, seen = 0, set()
    for r in items:
        if isinstance(r, Record):
            key = (r.trace_id, r.span_id, json.dumps(r.body, sort_keys=True, ensure_ascii=False))
            span = uniq.get((r.trace_id, r.span_id))
            if span is None:
                orphans += 1
            elif key not in seen:
                span.events += _record_events(r.body)
            seen.add(key)
    return list(uniq.values()), bad, orphans


# ---------- reading content --------------------------------------------------------------

def _structured(v: Any) -> Any:
    """Content should be recorded as structured values; many instrumentations still send JSON strings."""
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def _unflatten(attrs: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """OpenInference lists: prefix.0.document.id, prefix.1.document.id -> [{document.id: ..}, {..}]."""
    items: dict[int, dict[str, Any]] = {}
    for k, v in attrs.items():
        m = re.match(re.escape(prefix) + r"\.(\d+)\.(.+)$", k)
        if m:
            items.setdefault(int(m.group(1)), {})[m.group(2)] = v
    return [items[i] for i in sorted(items)]


LEGACY_ROLES = {"gen_ai.system.message": "system", "gen_ai.user.message": "user",
                "gen_ai.assistant.message": "assistant", "gen_ai.tool.message": "tool"}


def _parts(content: Any) -> list[dict[str, Any]]:
    """Message content -> GenAI parts. Accepts parts, plain text, or provider content blocks (text / toolUse / toolResult)."""
    c = _structured(content)
    if isinstance(c, str):
        return [{"type": "text", "content": c}] if c.strip() else []
    out = []
    for b in ([c] if isinstance(c, dict) else c if isinstance(c, list) else []):
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            out.append({"type": "text", "content": b.get("content") or b.get("text") or ""})
        elif b.get("type"):
            out.append(b)
        elif isinstance(b.get("text"), str):
            out.append({"type": "text", "content": b["text"]})
        elif isinstance(b.get("toolUse"), dict):
            out.append({"type": "tool_call", "id": b["toolUse"].get("toolUseId"), "name": b["toolUse"].get("name"), "arguments": b["toolUse"].get("input")})
        elif isinstance(b.get("toolResult"), dict):
            out.append({"type": "tool_call_response", "id": b["toolResult"].get("toolUseId"), "response": b["toolResult"].get("content")})
    return out


def _message_text(msg: dict[str, Any]) -> str:
    return "\n".join(str(p["content"]) for p in msg.get("parts") or [] if p.get("type") == "text" and p.get("content")).strip()


def _messages(span: Span, which: str) -> list[dict[str, Any]]:
    """Input or output messages of a span, as [{role, parts}], wherever the instrumentation put them."""
    key = f"gen_ai.{which}.messages"
    v = span.attrs.get(key)
    if v is None:                           # content recorded on events instead of span attributes
        found = [a[key] for _, a in span.events if key in a]
        v = (found[0] if which == "input" else found[-1]) if found else None
    v = _structured(v)
    if isinstance(v, list):
        return [{"role": m.get("role"), "parts": _parts(m["parts"] if "parts" in m else m.get("content"))} for m in v if isinstance(m, dict)]
    if which == "input":                    # per-message events from the older conventions
        old = [{"role": LEGACY_ROLES[n], "parts": _parts(a.get("content"))} for n, a in span.events if n in LEGACY_ROLES]
    else:
        old = [{"role": "assistant", "parts": _parts(a.get("message"))} for n, a in span.events if n == "gen_ai.choice"]
    if old:
        return old
    return [{"role": m.get("message.role"), "parts": _parts(m.get("message.content"))} for m in _unflatten(span.attrs, f"llm.{which}_messages")]


def _plain(v: Any) -> Any:
    """A tool result that is only text blocks, or a serialised tool message -> its text (parsed when it is JSON)."""
    v = _structured(v)
    if isinstance(v, dict) and "output" in v and set(v) <= {"output", "kwargs"}:
        v = v["output"]
    msg = _lc_message(v)
    if msg:
        return _structured(msg[1])
    if isinstance(v, list) and v and all(isinstance(b, dict) and isinstance(b.get("text", b.get("content")), str) and set(b) <= {"text", "content", "type"} for b in v):
        return _structured("\n".join(b.get("text", b.get("content")) for b in v))
    return v


def _last_text(msgs: list[dict[str, Any]], role: str) -> str:
    for m in reversed(msgs):
        if m.get("role") == role and _message_text(m):
            return _message_text(m)
    return ""


def _lc_message(m: Any) -> tuple[str, str] | None:
    """(role, text) of a LangChain message in the three shapes instrumentations serialise it to."""
    if isinstance(m, (list, tuple)) and len(m) == 2 and all(isinstance(x, str) for x in m):
        role, content = m
    elif isinstance(m, dict) and isinstance(m.get("kwargs"), dict) and isinstance(m.get("id"), list):      # {"lc": 1, "id": [..., "AIMessage"], "kwargs": {...}}
        role, content = m["kwargs"].get("type") or str(m["id"][-1]).removesuffix("Message").lower(), m["kwargs"].get("content")
    elif isinstance(m, dict) and isinstance(m.get("data"), dict) and "type" in m:                           # {"type": "ai", "data": {"content": ...}}
        role, content = m["type"], m["data"].get("content")
    else:
        return None
    role = {"human": "user", "ai": "assistant", "aimessagechunk": "assistant"}.get(str(role).lower(), str(role).lower())
    if isinstance(content, list):
        content = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return role, str(content or "").strip()


def _lc_text(obj: Any, role: str) -> str:
    """Last message with that role in a {"messages": [...]} state, possibly wrapped in inputs/outputs."""
    for wrap in ("inputs", "outputs", "input", "output"):
        if isinstance(obj, dict) and isinstance(obj.get(wrap), dict):
            obj = obj[wrap]
    msgs = obj.get("messages") if isinstance(obj, dict) else None
    for m in reversed(msgs if isinstance(msgs, list) else []):
        got = _lc_message(m)
        if got and got[0] == role and got[1]:
            return got[1]
    return ""


IO_KEYS = {"input": ("input.value", "gen_ai.task.input", "traceloop.entity.input"),
           "output": ("output.value", "gen_ai.task.output", "traceloop.entity.output")}


def _raw(span: Span, which: str) -> Any:
    """The span's whole input or output value, from its attributes or from the event record that replaced them."""
    v = next((span.attrs[k] for k in IO_KEYS[which] if span.attrs.get(k) not in (None, "")), None)
    if v is None and which == "input":
        v = next((a.get("content") for n, a in span.events if n in LEGACY_ROLES and a.get("content") not in (None, "")), None)
    if v is None and which == "output":
        v = next((a.get("message") for n, a in reversed(span.events) if n == "gen_ai.choice" and a.get("message") not in (None, "")), None)
    return v


def _io_value(span: Span, which: str) -> str:
    """A span's whole input or output: text, a LangChain message state, or JSON wrapping the text under an obvious key."""
    v = _raw(span, which)
    if v is None:
        return ""
    obj = _structured(v)
    if isinstance(obj, dict):
        text = _lc_text(obj, "user" if which == "input" else "assistant")
        if text or "messages" in obj or any(isinstance(obj.get(w), dict) for w in ("inputs", "outputs")):
            return text                     # a message state with no usable message: say nothing, do not dump the state
        for k in ("output", "answer", "response", "result", "content", "text") if which == "output" else ("input", "question", "query", "prompt", "text"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                return obj[k].strip()
        return json.dumps(obj, ensure_ascii=False)
    return "" if isinstance(obj, list) else str(v).strip()


def _literal(s: str) -> Any:
    """JSON, else a Python literal ("{'customer': 'C-01'}" is how one instrumentation writes tool input)."""
    v = _structured(s)
    if isinstance(v, str) and v[:1] in "[{(":
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def _args(v: Any) -> dict[str, Any]:
    v = _structured(v)
    if isinstance(v, dict) and isinstance(v.get("input_str"), str):      # {"input_str": "...", "tags": [...], "metadata": {...}}
        v = _literal(v["input_str"])
    if v in (None, ""):
        return {}
    return v if isinstance(v, dict) else {"input": v}


def _lg_node(span: Span) -> str | None:
    """Top-level LangGraph node a span ran in, when that node is itself a graph (ns 'billing_agent:<id>|tools:<id>')."""
    ns = span.attrs.get("traceloop.association.properties.langgraph_checkpoint_ns")
    if ns is None and "langgraph_checkpoint_ns" in str(span.attrs.get("metadata", "")):
        md = _structured(span.attrs["metadata"])
        ns = md.get("langgraph_checkpoint_ns") if isinstance(md, dict) else None
    return str(ns).split("|")[0].split(":")[0] if ns and "|" in str(ns) else None


# ---------- one trace -> one run ---------------------------------------------------------

@dataclass
class TraceRun:
    run: Run
    input: str
    start_ns: int
    case_attr: str | None = None
    scenario: str = "model"
    notes: list[str] = field(default_factory=list)


def trace_to_run(spans: list[Span], case_attrs: Iterable[str] = DEFAULT_CASE_ATTRS, system: str | None = None,
                 run_id: str = "otel", keep_control_tools: bool = False, handoff_tools: Iterable[str] = DEFAULT_HANDOFF_TOOLS) -> TraceRun:
    handoff_tools = list(handoff_tools)
    spans = sorted(spans, key=lambda s: (s.start_ns, s.end_ns))
    by_id = {s.span_id: s for s in spans}
    roots = [s for s in spans if not s.parent_id or s.parent_id not in by_id]
    root = roots[0] if roots else spans[0]

    def ancestors(s: Span) -> Iterator[Span]:
        seen = set()
        while s.parent_id and s.parent_id in by_id and s.parent_id not in seen:
            seen.add(s.parent_id)
            s = by_id[s.parent_id]
            yield s

    def agent_name(s: Span) -> str | None:
        return s.attrs.get("gen_ai.agent.name") or s.attrs.get("agent.name") or None

    def acting_agent(s: Span) -> str | None:
        if agent_name(s) and s.kind != "agent":
            return agent_name(s)
        # LangGraph's own record of the sub-graph beats an enclosing span: some instrumentations emit the
        # agent span beside the work it did, not around it.
        return _lg_node(s) or next((agent_name(a) for a in ancestors(s) if a.kind == "agent" and agent_name(a)), None)

    def wraps_agent(s: Span) -> bool:
        """An agent exposed as a tool: the tool span's nearest agent descendant is a different agent's run."""
        return any(next((x for x in ancestors(a) if x.kind in ("tool", "agent")), None) is s for a in agents)

    agents = [s for s in spans if s.kind == "agent"]
    inference = [s for s in spans if s.kind == "inference"]
    tools = [s for s in spans if s.kind == "tool"]
    retrievals = [s for s in spans if s.kind == "retrieval"]
    top_agents = [s for s in agents if not any(a.kind == "agent" for a in ancestors(s))]
    top_agent = next((s for s in agents if s.attrs.get("gen_ai.agent.invocation.root") is True), None) or (top_agents[0] if top_agents else None)
    last_agent = max(top_agents, key=lambda s: s.end_ns) if top_agents else top_agent
    notes: list[str] = []

    def said(s: Span | None, which: str) -> str:
        if s is None:
            return ""
        return _last_text(_messages(s, which), "user" if which == "input" else "assistant") or _io_value(s, which)

    # What the user asked: the root knows best (an orchestrator rewrites the request before each agent sees it).
    text_in = said(root, "input") or said(top_agent, "input") \
        or next((t for t in (said(a, "input") for a in agents if top_agent and agent_name(a) == agent_name(top_agent)) if t), "") \
        or next((t for t in (said(s, "input") for s in inference) if t), "")
    # The final answer: the root's, else the agent that finished last, else the last model call.
    output = said(root, "output") or said(last_agent, "output")
    if not output and top_agent:            # a graph reported as an agent twice over: the inner span of the same name holds the state
        output = next((t for t in (said(a, "output") for a in agents if a is not top_agent and agent_name(a) == agent_name(top_agent)) if t), "")
    if output and not said(root, "output") and len(top_agents) > 1:
        notes.append("output taken from the agent that finished last (several agents ran in turn and the root span carries no answer)")
    if not output:
        output = next((t for t in (said(s, "output") for s in sorted(inference, key=lambda s: s.end_ns, reverse=True)) if t), "")
        if output and len({agent_name(a) for a in agents if agent_name(a)}) > 1:
            notes.append("output taken from the last model call (no agent span carries the final answer): check it is the answer the user saw")
    if not output:
        refs = any(k.endswith("messages_ref") for s in spans for k in s.attrs)
        notes.append("no output: messages are stored outside the trace (messages_ref)" if refs else "no output: content was not recorded on the spans")

    # tool calls, hand-offs, skills
    calls: list[ToolCall] = []
    # An agent span that only wraps other agents (a graph or workflow reported as an agent) did not take a turn itself.
    acted = {acting_agent(s) for s in [*inference, *tools]}
    wrappers = {id(a) for a in agents if agent_name(a) not in acted
                and any(agent_name(x) != agent_name(a) and any(y is a for y in ancestors(x)) for x in agents if agent_name(x))}
    moves: list[tuple[int, str]] = [(s.start_ns, agent_name(s)) for s in agents if agent_name(s) and id(s) not in wrappers]
    if not moves:                           # no named agent spans: LangGraph still says which sub-graph each span ran in
        moves = [(s.start_ns, _lg_node(s)) for s in spans if _lg_node(s)]
    skills: list[str] = []
    for s in tools:
        target, skill = s.attrs.get("gen_ai.transfer.target.name"), s.attrs.get("gen_ai.skill.name")
        if target:
            moves.append((s.start_ns, str(target)))
        if skill and skill not in skills:
            skills.append(str(skill))
        name = s.attrs.get("gen_ai.tool.name") or s.attrs.get("tool.name") or re.sub(r"^execute_tool\s+", "", s.name)
        if (target or skill or wraps_agent(s) or any(fnmatch.fnmatchcase(str(name), pat) for pat in handoff_tools)) and not keep_control_tools:
            continue                        # a transfer or an agent-as-tool is a hand-off, a skill load is a skill: not business tool calls
        args = s.attrs.get("gen_ai.tool.call.arguments")
        result = s.attrs.get("gen_ai.tool.call.result")
        if args is None:
            args = next((a.get("content") for n, a in s.events if n == "gen_ai.tool.message"), None)
        if result is None:
            result = next((a.get("message") for n, a in s.events if n == "gen_ai.choice"), None)
        if s.oi_kind in ("TOOL", "AGENT"):
            if args is None:
                args = _raw(s, "input")
                call = _structured(_raw(by_id[s.parent_id], "input")) if s.parent_id in by_id else None
                call = call.get("tool_call") if isinstance(call, dict) else None
                if isinstance(call, dict) and call.get("name") == name and isinstance(call.get("args"), dict):
                    args = call["args"]     # LangGraph's tool node keeps the named arguments; the tool span only has the bare value
            result = result if result is not None else _raw(s, "output")
        failed_call = s.error or s.attrs.get("gen_ai.tool.status") == "error"
        err = (str(s.attrs.get("error.type") or s.status_message or "error")) if failed_call else None
        calls.append(ToolCall(name=str(name), args=_args(args), agent=acting_agent(s), result=_plain(result), error=err))
    if not tools:                           # no tool spans: fall back to the tool calls the model asked for
        for s in inference:
            for m in _messages(s, "output"):
                for p in m["parts"]:
                    if p.get("type") == "tool_call" and p.get("name"):
                        calls.append(ToolCall(name=str(p["name"]), args=_args(p.get("arguments")), agent=acting_agent(s)))
        if calls:
            notes.append("tool calls read from model output (no execute_tool spans): results and errors unknown")
    handoffs: list[str] = []
    for _, a in sorted(moves, key=lambda x: x[0]):
        if not handoffs or handoffs[-1] != a:
            handoffs.append(a)

    # retrieved documents
    docs: list[Retrieved] = []
    for s in retrievals:
        found = _structured(s.attrs.get("gen_ai.retrieval.documents"))
        if isinstance(found, list):
            items = [{"id": d.get("id"), "score": d.get("score"), "text": d.get("content") or d.get("text") or ""} for d in found if isinstance(d, dict)]
        else:
            items = [{"id": d.get("document.id"), "score": d.get("document.score"), "text": d.get("document.content") or ""}
                     for d in _unflatten(s.attrs, "retrieval.documents")]
        for i, d in enumerate(items):
            doc_id = str(d["id"]) if d["id"] not in (None, "") else f"{s.span_id[:8]}-{i}"
            if doc_id not in {x.doc_id for x in docs}:
                score = float(d["score"]) if isinstance(d["score"], (int, float)) else None
                docs.append(Retrieved(doc_id=doc_id, text=str(d["text"] or ""), score=score))

    # usage: model calls only, so an agent span that repeats the total is not counted twice
    def tokens(s: Span, new: str, oi: str) -> int:
        v = s.attrs.get(f"gen_ai.usage.{new}_tokens", s.attrs.get(f"llm.token_count.{oi}"))
        return int(v) if isinstance(v, (int, float)) else 0
    tin, tout = sum(tokens(s, "input", "prompt") for s in inference), sum(tokens(s, "output", "completion") for s in inference)
    if not (tin or tout):
        tin, tout = sum(tokens(s, "input", "prompt") for s in top_agents), sum(tokens(s, "output", "completion") for s in top_agents)
    start, end = min(s.start_ns for s in spans), max(s.end_ns for s in spans)
    latency = ((root.end_ns - root.start_ns) if len(roots) == 1 and root.end_ns > root.start_ns else max(end - start, 0)) / 1e6

    model = next((s.attrs.get("gen_ai.response.model") or s.attrs.get("gen_ai.request.model") or s.attrs.get("llm.model_name") for s in inference), None)
    name = top_agent and agent_name(top_agent)
    if name and top_agent.attrs.get("gen_ai.agent.version"):
        name = f"{name}@{top_agent.attrs['gen_ai.agent.version']}"
    failed = next((s for s in (root, top_agent) if s and s.error), None)
    case_attr = None
    for key in case_attrs:
        hit = next((s.attrs[key] for s in [root, *spans] if s.attrs.get(key) not in (None, "")), None)   # never the resource: that is per service
        if hit not in (None, ""):
            case_attr = str(hit)
            break

    run = Run(case_id="", run_id=run_id, system=str(system or name or model or root.resource.get("service.name") or "otel"),
              output=output or "", retrieved=docs, tool_calls=calls, handoffs=handoffs, skills_loaded=skills, trace_id=root.trace_id,
              usage=Usage(input_tokens=tin, output_tokens=tout, latency_ms=round(latency, 3)),
              error=(str(failed.attrs.get("error.type") or failed.status_message or "error") if failed else None))
    scenario = "multi_agent" if len(set(handoffs)) > 1 else "agent" if (calls or agents) else "rag" if docs else "model"
    return TraceRun(run=run, input=text_in or "", start_ns=start, case_attr=case_attr, scenario=scenario, notes=notes)


# ---------- many traces -> runs.jsonl ------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip().casefold()


@dataclass
class ImportReport:
    files: list[str] = field(default_factory=list)
    spans: int = 0
    not_spans: int = 0
    setup_traces: int = 0
    orphan_records: int = 0
    genai_spans: int = 0
    traces: int = 0
    runs: list[Run] = field(default_factory=list)
    by_attribute: int = 0
    by_input: int = 0
    unmatched: list[str] = field(default_factory=list)          # trace ids
    ambiguous_inputs: int = 0
    unknown_case_ids: list[str] = field(default_factory=list)
    draft_cases: list[dict[str, Any]] = field(default_factory=list)
    flagged: dict[str, list[str]] = field(default_factory=dict)
    notes: dict[str, int] = field(default_factory=dict)

    def markdown(self) -> str:
        r = self.runs
        n = len(r) or 1
        lines = ["# OTel import report", "",
                 f"- Read {self.spans} spans in {self.traces} traces from {len(self.files)} path(s); {self.genai_spans} spans carry GenAI or OpenInference attributes.",
                 f"- Wrote {len(r)} runs: {self.by_attribute} matched to a case by span attribute, {self.by_input} by identical input text, {len(self.unmatched)} unmatched.",
                 f"- With an output to grade: {sum(1 for x in r if x.output)}/{len(r)}. With tool calls: {sum(1 for x in r if x.tool_calls)}. "
                 f"With retrieved documents: {sum(1 for x in r if x.retrieved)}. With more than one agent: {sum(1 for x in r if len(set(x.handoffs)) > 1)}.",
                 f"- Cases seen more than once (scored as trials): {len({x.case_id for x in r if x.trial > 0})}."]
        if self.not_spans:
            lines.append(f"- Skipped {self.not_spans} JSON object(s) that are not spans.")
        if self.orphan_records:
            lines.append(f"- {self.orphan_records} event record(s) point at spans that are not in these files: export the spans as well, or their content cannot be placed.")
        if self.setup_traces:
            lines.append(f"- Skipped {self.setup_traces} trace(s) that only create an agent or a store: nothing ran in them.")
        if self.spans and not self.genai_spans:
            lines += ["", "**No span carries `gen_ai.*` or `openinference.*` attributes.** These look like plain HTTP or database spans: "
                          "instrument the model, tool and agent calls first."]
        if self.notes:
            lines += ["", "## Things a reviewer should know", ""] + [f"- {k}: {v} trace(s), {v / n:.0%}" for k, v in sorted(self.notes.items(), key=lambda x: -x[1])]
            if any(k.startswith("no output") for k in self.notes):
                lines.append("- Content is opt-in in the GenAI conventions (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`, or the option your "
                             "instrumentation documents). Without it there is nothing for text metrics or judges to read.")
        if self.ambiguous_inputs:
            lines.append(f"- {self.ambiguous_inputs} trace(s) had an input that matches more than one case: left unmatched. Tag the root span with `aief.case_id`.")
        if self.unknown_case_ids:
            lines.append(f"- Case ids on spans that are not in the case file: {', '.join(sorted(set(self.unknown_case_ids))[:10])}")
        if self.unmatched:
            lines += ["", "## Unmatched traces", "",
                      "These have no case, so they carry no expectation and only reference-free metrics can score them."]
            if self.draft_cases:
                lines.append(f"{len(self.draft_cases)} draft case(s) were written from their inputs. A draft has an input and nothing else: "
                             "add what a correct answer must contain, then `aief approve`.")
            else:
                lines.append("Pass `--emit-cases FILE` to write input-only draft cases for them, or `--cases FILE` to match against a golden dataset.")
        if self.flagged:
            lines += ["", "## Possible sensitive data in draft cases", ""] + [f"- `{k}`: {', '.join(v)}" for k, v in self.flagged.items()]
        lines += ["", "Traces are production data. Check `runs.jsonl` and any draft cases before they leave the machine they were imported on."]
        return "\n".join(lines) + "\n"


def import_traces(paths: Iterable[str | Path], cases: list[Case] | None = None, case_attrs: Iterable[str] = DEFAULT_CASE_ATTRS,
                  system: str | None = None, run_id: str = "otel", keep_control_tools: bool = False,
                  emit_cases: bool = False, usecase: str = "otel", handoff_tools: Iterable[str] = DEFAULT_HANDOFF_TOOLS) -> ImportReport:
    from ..ingest import _stable_id, sensitive_flags

    paths = list(paths)
    spans, bad, orphans = read_spans(paths)
    rep = ImportReport(files=[str(p) for p in paths], spans=len(spans), not_spans=bad, orphan_records=orphans,
                       genai_spans=sum(1 for s in spans if s.kind != "other" or any(k.startswith("gen_ai.") for k in s.attrs)))
    traces: dict[str, list[Span]] = {}
    for s in spans:
        traces.setdefault(s.trace_id, []).append(s)
    for tid in [t for t, ss in traces.items() if any(s.op in SETUP_OPS for s in ss) and all(s.op in SETUP_OPS or s.kind == "other" for s in ss)]:
        del traces[tid]
        rep.setup_traces += 1
    rep.traces = len(traces)

    known = {c.id for c in cases} if cases is not None else None
    by_input: dict[str, list[str]] = {}
    for c in cases or []:
        if c.input:
            by_input.setdefault(_norm(c.input), []).append(c.id)

    out = sorted((trace_to_run(t, case_attrs, system, run_id, keep_control_tools, handoff_tools) for t in traces.values()), key=lambda x: x.start_ns)
    drafts: dict[str, dict[str, Any]] = {}
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for t in out:
        for note in t.notes:
            rep.notes[note] = rep.notes.get(note, 0) + 1
        hits = by_input.get(_norm(t.input), []) if t.input else []
        if t.case_attr and (known is None or t.case_attr in known):
            t.run.case_id, rep.by_attribute = t.case_attr, rep.by_attribute + 1
        elif len(hits) == 1:
            t.run.case_id, rep.by_input = hits[0], rep.by_input + 1
        else:
            if t.case_attr:
                rep.unknown_case_ids.append(t.case_attr)
            rep.ambiguous_inputs += len(hits) > 1
            rep.unmatched.append(t.run.trace_id or "")
            t.run.case_id = f"trace-{(t.run.trace_id or '')[:12]}"
            if emit_cases and t.input:
                cid = _stable_id(usecase, t.input)
                t.run.case_id = cid
                if cid not in drafts:
                    case = {"id": cid, "scenario": t.scenario, "input": t.input,
                            "meta": {"status": "draft", "generated_by": "otel", "trace_id": t.run.trace_id, "ingested_at": now}}
                    flags = sensitive_flags(case)
                    if flags:
                        case["meta"]["flags"] = flags
                        rep.flagged[cid] = flags
                    drafts[cid] = case
    seen: dict[str, int] = {}
    for t in out:                           # several traces for one case are trials, in the order they happened
        t.run.trial = seen.get(t.run.case_id, 0)
        seen[t.run.case_id] = t.run.trial + 1
    rep.runs = [t.run for t in out]
    rep.draft_cases = list(drafts.values())
    return rep
