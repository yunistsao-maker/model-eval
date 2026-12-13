import json, os, sys
sys.argv = [sys.argv[0], "x"]
src = open("emit_strands.py").read().split("for _ in range")[0]
exec(src)
mode = os.environ["MODE"]

@tool
def flaky_lookup(customer: str) -> str:
    """Look up a customer in a system that is down."""
    raise TimeoutError("billing system did not answer")

if mode == "error":
    a = Agent(name="billing_agent", model=Scripted([{"tool": "flaky_lookup", "args": {"customer": "C-01"}}, {"text": "系統暫時無法查詢，請稍後再試。"}]),
              tools=[flaky_lookup], callback_handler=None)
    a("查一下 C-01 的帳單")
elif mode == "swarm":
    from strands.multiagent import Swarm
    router = Agent(name="router", model=Scripted([{"tool": "handoff_to_agent", "args": {"agent_name": "billing_agent", "message": "重複扣款，請退款"}},
                                                  {"text": "已轉交帳務。"}]), callback_handler=None)
    billing = Agent(name="billing_agent", model=Scripted([{"tool": "lookup_invoice", "args": {"customer": "C-01"}}, {"text": "退款已送出。"}]),
                    tools=[lookup_invoice], callback_handler=None)
    r = Swarm([router, billing])("我被重複扣款，請幫我退款。")
    print("swarm status", r.status)
elif mode == "trials":
    for i in range(3):
        a = Agent(name="helpdesk", model=Scripted([{"text": f"答案 {i}"}]), callback_handler=None, trace_attributes={"aief.case_id": "c-1"})
        a("同一題")
spans = exp.get_finished_spans()
with open(mode + ".sdk.json", "w") as f:
    for s in spans: f.write(s.to_json() + "\n")
for s in spans:
    a = dict(s.attributes)
    print("-", s.name, "| status", s.status.status_code.name, s.status.description, "|", {k: str(v)[:60] for k, v in a.items() if k in ("gen_ai.operation.name","gen_ai.agent.name","gen_ai.tool.name","gen_ai.tool.status","error.type") or "transfer" in k or "swarm" in k or "multiagent" in k})
