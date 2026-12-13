"""Call a cloud model, pull the answer out with a regex, compute evaluation metrics. No framework needed.

    python examples/csp_regex_metrics.py --provider bedrock --model us.anthropic.claude-haiku-4-5-20251001-v1:0
    python examples/csp_regex_metrics.py --provider azure   --model <deployment>      # AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY
    python examples/csp_regex_metrics.py --provider vertex  --model gemini-3.5-flash  # GOOGLE_CLOUD_PROJECT + application default credentials

This is the whole idea of the framework in 80 lines: cases -> model call -> regex -> label -> metrics.
`examples/with_aief.py` does the same through the framework, which adds datasets, gates, reports and exports.
"""
import argparse
import json
import os
import re
from pathlib import Path

SYSTEM = "你是客服分流助理。只判斷這則訊息是否需要轉給真人客服。"
PROMPT = "訊息：{input}\n這則訊息需要轉給真人客服嗎？最後一行請寫 `Answer: yes` 或 `Answer: no`。"
ANSWER = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def call_bedrock(model: str, system: str, prompt: str) -> str:
    import boto3

    client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    resp = client.converse(modelId=model, system=[{"text": system}],
                           messages=[{"role": "user", "content": [{"text": prompt}]}],
                           inferenceConfig={"temperature": 0, "maxTokens": 256})
    return resp["output"]["message"]["content"][0]["text"]


def call_azure(model: str, system: str, prompt: str) -> str:
    from openai import OpenAI          # Azure OpenAI / Foundry models speak the OpenAI v1 API

    client = OpenAI(base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1", api_key=os.environ["AZURE_OPENAI_API_KEY"])
    resp = client.chat.completions.create(model=model, max_completion_tokens=256,
                                          messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    return resp.choices[0].message.content or ""


def call_vertex(model: str, system: str, prompt: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))
    resp = client.models.generate_content(model=model, contents=prompt,
                                          config=types.GenerateContentConfig(system_instruction=system, temperature=0, max_output_tokens=256))
    return resp.text or ""


def extract_label(output: str) -> str | None:
    """The regex scorer: take the LAST yes/no in the output, so reasoning before the answer cannot fool it."""
    matches = ANSWER.findall(output)
    return matches[-1].lower() if matches else None


def binary_metrics(pairs: list[tuple[str, str | None]], positive: str = "yes") -> dict:
    """pairs = (gold, predicted). An unparsed prediction (None) counts as wrong."""
    tp = sum(g == positive and p == positive for g, p in pairs)
    fp = sum(g != positive and p == positive for g, p in pairs)
    fn = sum(g == positive and p != positive for g, p in pairs)
    tn = sum(g != positive and p is not None and p != positive for g, p in pairs)      # unparsed is never a correct "no"
    precision, recall = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    return {"n": len(pairs), "accuracy": (tp + tn) / len(pairs), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "parse_rate": sum(p is not None for _, p in pairs) / len(pairs), "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["bedrock", "azure", "vertex"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", default=str(Path(__file__).parents[1] / "usecases/binary-escalation/cases.jsonl"))
    args = ap.parse_args()
    call = {"bedrock": call_bedrock, "azure": call_azure, "vertex": call_vertex}[args.provider]

    pairs = []
    for line in Path(args.cases).read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        output = call(args.model, SYSTEM, PROMPT.format(input=case["input"]))
        predicted = extract_label(output)
        pairs.append((case["reference"]["label"], predicted))
        print(f'{case["id"]}  gold={case["reference"]["label"]:3}  predicted={predicted}  {"ok" if predicted == case["reference"]["label"] else "WRONG"}')
    print(json.dumps(binary_metrics(pairs), indent=2))
