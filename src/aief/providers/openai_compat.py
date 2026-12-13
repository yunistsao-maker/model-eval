"""Any OpenAI-compatible /chat/completions endpoint, using only the standard library.

Covers Azure OpenAI and Microsoft Foundry models (base_url https://<resource>.openai.azure.com/openai/v1),
Vertex AI's OpenAI-compatible endpoint, Bedrock's OpenAI-compatible endpoint, and self-hosted vLLM/Ollama.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from . import ModelResponse, Provider


class OpenAICompatProvider(Provider):
    def _headers(self) -> dict[str, str]:
        cfg, h = self.cfg, {"Content-Type": "application/json"}
        if cfg.auth == "entra":
            # Keyless Azure: pip install azure-identity; uses managed identity, az login or the CI OIDC login.
            from azure.identity import DefaultAzureCredential

            token = DefaultAzureCredential().get_token(cfg.extra.get("scope", "https://cognitiveservices.azure.com/.default"))
            h["Authorization"] = f"Bearer {token.token}"
            return h
        key = os.environ.get(cfg.api_key_env or "", "")
        if not key and cfg.auth != "none":
            raise RuntimeError(f"endpoint '{cfg.name}': environment variable {cfg.api_key_env!r} is not set")
        if cfg.provider == "azure_openai" and cfg.auth == "api_key":
            h["api-key"] = key
        elif key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def generate(self, prompt: str, system: str | None = None, **ctx: Any) -> ModelResponse:
        cfg = self.cfg
        if not cfg.base_url:
            raise RuntimeError(f"endpoint '{cfg.name}': base_url is required")
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": cfg.model, "messages": messages, cfg.max_tokens_param: cfg.max_tokens}
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        body.update(cfg.extra.get("body", {}))
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        if cfg.extra.get("api_version"):
            url += f"?api-version={cfg.extra['api_version']}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=self._headers(), method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=cfg.extra.get("timeout", 120)) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"endpoint '{cfg.name}' returned HTTP {e.code}: {detail}") from e
        latency = (time.perf_counter() - t0) * 1000
        usage = data.get("usage") or {}
        return ModelResponse(text=data["choices"][0]["message"].get("content") or "",
                             input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
                             latency_ms=latency, raw=None)
