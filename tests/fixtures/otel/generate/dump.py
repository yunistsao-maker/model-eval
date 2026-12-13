import base64, json
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

def setup(service="support-agents"):
    exp = InMemorySpanExporter()
    tp = TracerProvider(resource=Resource.create({"service.name": service}))
    tp.add_span_processor(SimpleSpanProcessor(exp))
    trace.set_tracer_provider(tp)
    return exp, tp

def _hex(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("traceId", "spanId", "parentSpanId") and isinstance(v, str): node[k] = base64.b64decode(v).hex()
            else: _hex(v)
    elif isinstance(node, list):
        for v in node: _hex(v)
    return node

def dump(exp, out, show=True, keys=()):
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    spans = exp.get_finished_spans()
    by = {}
    for s in spans: by.setdefault(s.context.trace_id, []).append(s)
    with open(out, "w", encoding="utf-8") as f:
        for ss in by.values(): f.write(json.dumps(_hex(MessageToDict(encode_spans(ss))), ensure_ascii=False) + "\n")
    if show:
        ids = {s.context.span_id: s.name for s in spans}
        for s in sorted(spans, key=lambda s: s.start_time):
            a = dict(s.attributes or {})
            par = ids.get(s.parent.span_id) if s.parent else None
            print("-", s.name, "| parent:", par, "| status", s.status.status_code.name)
            print("    ", {k: str(v)[:110] for k, v in a.items() if not keys or any(x in k for x in keys)})
            for e in s.events: print("     event:", e.name, {k: str(v)[:110] for k, v in (e.attributes or {}).items()})
    print(len(spans), "spans,", len(by), "traces ->", out)

def dump_split(exp, out):
    """Apply the AWS distro's content split to the finished spans; write stripped spans and the event records."""
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
    try:
        from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter as MemLogs
    except ImportError:
        from opentelemetry.sdk._logs.export import InMemoryLogExporter as MemLogs
    from amazon.opentelemetry.distro.llo_handler import LLOHandler
    logs = MemLogs(); lp = LoggerProvider(); lp.add_log_record_processor(SimpleLogRecordProcessor(logs))
    stripped = LLOHandler(lp).process_spans(list(exp.get_finished_spans()))
    with open(out + ".spans.otlp.json", "w") as f: json.dump(_hex(MessageToDict(encode_spans(stripped))), f, ensure_ascii=False)
    with open(out + ".logs.otlp.json", "w") as f: json.dump(_hex(MessageToDict(encode_logs(logs.get_finished_logs()))), f, ensure_ascii=False)
    print("split:", len(stripped), "spans,", len(logs.get_finished_logs()), "event records ->", out)
