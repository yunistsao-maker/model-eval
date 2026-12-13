"""Amazon Bedrock via the Converse API (works for every Bedrock chat model and inference profile)."""
from __future__ import annotations

import time
from typing import Any

from . import ModelResponse, Provider


class BedrockProvider(Provider):
    def __init__(self, cfg):
        super().__init__(cfg)
        import boto3  # pip install "ai-app-eval-framework[aws]"

        # Credentials come from the normal AWS chain: env vars, profile, SSO, or the CI job's OIDC role.
        self.client = boto3.client("bedrock-runtime", region_name=cfg.region or "us-east-1")

    def generate(self, prompt: str, system: str | None = None, **ctx: Any) -> ModelResponse:
        inference: dict[str, Any] = {"maxTokens": self.cfg.max_tokens}
        if self.cfg.temperature is not None:
            inference["temperature"] = self.cfg.temperature
        kwargs: dict[str, Any] = {
            "modelId": self.cfg.model,          # model id or inference profile id, e.g. us.anthropic.claude-...
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": inference,
        }
        if system:
            kwargs["system"] = [{"text": system}]
        t0 = time.perf_counter()
        resp = self.client.converse(**kwargs)
        wall = (time.perf_counter() - t0) * 1000
        text = "".join(part.get("text", "") for part in resp["output"]["message"]["content"])
        usage = resp.get("usage", {})
        return ModelResponse(text=text, input_tokens=usage.get("inputTokens", 0), output_tokens=usage.get("outputTokens", 0),
                             latency_ms=resp.get("metrics", {}).get("latencyMs", wall), raw=None)
