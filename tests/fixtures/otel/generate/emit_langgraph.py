import sys
from typing import Annotated
from dump import setup, dump
exp, tp = setup()
mode = sys.argv[1]
if mode == "openinference":
    from openinference.instrumentation.langchain import LangChainInstrumentor
    LangChainInstrumentor().instrument(tracer_provider=tp)
else:
    from opentelemetry.instrumentation.langchain import LangchainInstrumentor
    LangchainInstrumentor().instrument(tracer_provider=tp)

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.types import Command

class Scripted(BaseChatModel):
    steps: list
    i: int = 0
    def bind_tools(self, tools, **kw): return self
    @property
    def _llm_type(self): return "scripted"
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        step = self.steps[min(self.i, len(self.steps) - 1)]; self.i += 1
        usage = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
        if "tool" in step:
            msg = AIMessage(content="", tool_calls=[{"name": step["tool"], "args": step["args"], "id": f"call_{self.i}"}], usage_metadata=usage)
        else:
            msg = AIMessage(content=step["text"], usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=msg)])

@tool
def lookup_invoice(customer: str) -> dict:
    """Look up the latest invoice of a customer."""
    return {"invoice": "INV-9", "charged_twice": True}

@tool
def refund(invoice: str) -> dict:
    """Refund an invoice."""
    return {"status": "refunded", "invoice": invoice}

@tool
def transfer_to_billing_agent(state: Annotated[dict, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """Hand the conversation to the billing agent."""
    note = ToolMessage("Transferred to billing_agent", name="transfer_to_billing_agent", tool_call_id=tool_call_id)
    return Command(goto="billing_agent", graph=Command.PARENT, update={"messages": state["messages"] + [note]})

router = create_react_agent(Scripted(steps=[{"tool": "transfer_to_billing_agent", "args": {}}, {"text": "done"}]), [transfer_to_billing_agent], name="router")
billing = create_react_agent(Scripted(steps=[{"tool": "lookup_invoice", "args": {"customer": "C-01"}}, {"tool": "refund", "args": {"invoice": "INV-9"}},
                                             {"text": "已確認重複扣款，INV-9 的退款已送出，3 到 5 個工作天入帳。"}]), [lookup_invoice, refund], name="billing_agent")
g = StateGraph(MessagesState)
g.add_node("router", router, destinations=("billing_agent",))
g.add_node("billing_agent", billing)
g.add_edge(START, "router")
app = g.compile(name="support")
out = app.invoke({"messages": [("user", "我被重複扣款，請幫我退款。")]})
print("final:", out["messages"][-1].content)
import os
if os.environ.get("SPLIT"):
    from dump import dump_split; dump_split(exp, sys.argv[2])
else:
    dump(exp, sys.argv[2], show=False)
