"""Google Cloud (Gemini Enterprise Agent Platform, formerly Vertex AI) via the google-genai SDK."""
from __future__ import annotations

import time
from typing import Any

from . import ModelResponse, Provider


class VertexProvider(Provider):
    def __init__(self, cfg):
        super().__init__(cfg)
        from google import genai  # pip install "ai-app-eval-framework[gcp]"

        # vertexai=True keeps calls on the enterprise platform with ADC / workload identity.
        # Without it the client silently talks to the Gemini Developer API instead.
        self.client = genai.Client(vertexai=True, project=cfg.project, location=cfg.region or "global")

    def generate(self, prompt: str, system: str | None = None, **ctx: Any) -> ModelResponse:
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system, temperature=self.cfg.temperature,
                                             max_output_tokens=self.cfg.max_tokens)
        t0 = time.perf_counter()
        resp = self.client.models.generate_content(model=self.cfg.model, contents=prompt, config=config)
        latency = (time.perf_counter() - t0) * 1000
        um = resp.usage_metadata
        return ModelResponse(text=resp.text or "", input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                             output_tokens=getattr(um, "candidates_token_count", 0) or 0, latency_ms=latency)
