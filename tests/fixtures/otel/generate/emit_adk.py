import asyncio, json, sys
from dump import setup, dump
exp, tp = setup()
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

class Scripted(BaseLlm):
    steps: list = []
    i: int = 0
    async def generate_content_async(self, llm_request, stream=False):
        step = self.steps[min(self.i, len(self.steps) - 1)]; self.i += 1
        part = types.Part(function_call=types.FunctionCall(name=step["tool"], args=step["args"])) if "tool" in step else types.Part(text=step["text"])
        yield LlmResponse(content=types.Content(role="model", parts=[part]),
                          usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=120, candidates_token_count=30, total_token_count=150))

def lookup_invoice(customer: str) -> dict:
    """Look up the latest invoice of a customer."""
    return {"invoice": "INV-9", "charged_twice": True}

def refund(invoice: str) -> dict:
    """Refund an invoice."""
    return {"status": "refunded", "invoice": invoice}

billing = LlmAgent(name="billing_agent", description="Handles billing and refunds.", tools=[lookup_invoice, refund],
                   model=Scripted(model="scripted", steps=[{"tool": "lookup_invoice", "args": {"customer": "C-01"}}, {"tool": "refund", "args": {"invoice": "INV-9"}},
                                                             {"text": "已確認重複扣款，INV-9 的退款已送出，3 到 5 個工作天入帳。"}]))
router = LlmAgent(name="router", description="Routes requests.", sub_agents=[billing],
                  model=Scripted(model="scripted", steps=[{"tool": "transfer_to_agent", "args": {"agent_name": "billing_agent"}}, {"text": "done"}]))

async def main():
    runner = InMemoryRunner(agent=router, app_name="support")
    s = await runner.session_service.create_session(app_name="support", user_id="u1")
    async for ev in runner.run_async(user_id="u1", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text="我被重複扣款，請幫我退款。")])):
        if ev.content and ev.content.parts:
            p = ev.content.parts[0]
            print("event:", ev.author, (p.text or (p.function_call and p.function_call.name) or (p.function_response and "response:" + p.function_response.name)))
asyncio.run(main())
import os
if os.environ.get("SPLIT"):
    from dump import dump_split; dump_split(exp, sys.argv[1])
else:
    dump(exp, sys.argv[1], show=False)
