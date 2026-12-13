# Trace fixtures

Real spans from real frameworks, produced offline: each script in `generate/` runs a two-agent support
flow (`router` hands a refund request to `billing_agent`, which calls `lookup_invoice` and `refund`) with a
scripted stand-in for the model. The spans are what each SDK emits; the content is invented. Local file
paths inside recorded stack traces were shortened to `site-packages/...`.

| File | Made with | What it exercises |
| --- | --- | --- |
| `adk.otlp.jsonl`, `adk-no-content.otlp.jsonl` | google-adk 2.16.1, with and without content capture | `transfer_to_agent`, sibling agent spans under `invoke_workflow` |
| `langgraph-openinference.otlp.jsonl` | langgraph 1.3.3 + openinference-instrumentation-langchain 0.1.93 | no agent names on spans: agents come from `langgraph_checkpoint_ns`; LangChain message state as input and output |
| `langgraph-openllmetry.otlp.jsonl` | langgraph 1.3.3 + opentelemetry-instrumentation-langchain 0.64.0 | agent spans emitted beside the work, a graph reported as an agent, `create_agent` traces |
| `agentcore-split.spans.otlp.json`, `agentcore-split.records.otlp.json` | strands-agents 1.69.0 behind `BedrockAgentCoreApp` (bedrock-agentcore 1.30.0), then `LLOHandler` from aws-opentelemetry-distro 0.24.0 | content moved off the spans into event records, joined by trace id and span id |
| `strands-swarm.sdk.json`, `strands-tool-error.sdk.json` | strands-agents 1.69.0 | `handoff_to_agent`, a tool that raises |

Not covered: spans exported from a deployed AgentCore runtime through CloudWatch. The split above is the
distro's own code run locally; the CloudWatch record layout in the tests follows the AWS documentation
("Understanding input spans") and has not been compared with a real export.
