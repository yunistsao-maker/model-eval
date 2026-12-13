"""Model endpoints. One small interface, so the same taskspec runs against Bedrock, Azure, Vertex or any
OpenAI-compatible serverless endpoint by changing one name in config/endpoints.yaml.

Secrets never live in config files or in the UI: an endpoint names the *environment variable* that holds
the key (`api_key_env`), or relies on the cloud SDK's own credential chain (AWS profile/role, Entra ID, ADC).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: Any = None


@dataclass
class EndpointConfig:
    name: str
    provider: str                       # bedrock | azure_openai | vertex | openai_compat | mock
    model: str = ""
    region: str | None = None           # bedrock region / vertex location
    base_url: str | None = None         # azure_openai / openai_compat
    api_key_env: str | None = None      # NAME of the env var holding the key, never the key
    auth: str = "api_key"               # api_key | bearer_env | entra (azure) | adc (vertex) | aws (bedrock)
    project: str | None = None          # vertex project
    temperature: float | None = 0.0
    max_tokens: int = 1024
    max_tokens_param: str = "max_tokens"    # some chat-completions models want max_completion_tokens
    price_in_per_mtok: float | None = None  # USD per 1M input tokens, for the cost column
    price_out_per_mtok: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """What the UI may see: no secret values, only whether the key variable is set."""
        d = {k: getattr(self, k) for k in ("name", "provider", "model", "region", "base_url", "api_key_env", "auth",
                                           "project", "temperature", "max_tokens")}
        d["key_present"] = bool(self.api_key_env and os.environ.get(self.api_key_env))
        return d

    def cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.price_in_per_mtok is None or self.price_out_per_mtok is None:
            return None
        return (input_tokens * self.price_in_per_mtok + output_tokens * self.price_out_per_mtok) / 1e6


class Provider:
    def __init__(self, cfg: EndpointConfig):
        self.cfg = cfg

    def generate(self, prompt: str, system: str | None = None, **ctx: Any) -> ModelResponse:  # pragma: no cover
        raise NotImplementedError


_FIELDS = set(EndpointConfig.__dataclass_fields__)


def endpoint_from_dict(name: str, d: dict[str, Any]) -> EndpointConfig:
    known = {k: v for k, v in d.items() if k in _FIELDS and k != "name"}
    extra = {k: v for k, v in d.items() if k not in _FIELDS}
    if "api_key" in extra:
        raise ValueError(f"endpoint '{name}': put the key in an environment variable and set api_key_env to its name")
    return EndpointConfig(name=name, **known, extra=extra)


def load_endpoints(path: str | Path | None = None) -> dict[str, EndpointConfig]:
    path = Path(path or os.environ.get("AIEF_ENDPOINTS", "config/endpoints.yaml"))
    # Built-in offline endpoints. The two mock judges differ only in leniency, to demonstrate calibration:
    # the lenient one passes many wrong answers (low TNR), the strict one rarely does.
    eps = {"mock": EndpointConfig(name="mock", provider="mock", model="mock-1"),
           "mock-weak": EndpointConfig(name="mock-weak", provider="mock", model="mock-weak", extra={"error_rate": 0.4}),
           "mock-lenient-judge": EndpointConfig(name="mock-lenient-judge", provider="mock", model="mock-judge-a", extra={"leniency": 0.6}),
           "mock-strict-judge": EndpointConfig(name="mock-strict-judge", provider="mock", model="mock-judge-b", extra={"leniency": 0.04})}
    if path.exists():
        for name, d in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("endpoints", {}).items():
            eps[name] = endpoint_from_dict(name, d)
    return eps


def get_provider(cfg: EndpointConfig) -> Provider:
    if cfg.provider == "mock":
        from .mock import MockProvider
        return MockProvider(cfg)
    if cfg.provider == "bedrock":
        from .bedrock import BedrockProvider
        return BedrockProvider(cfg)
    if cfg.provider in ("azure_openai", "openai_compat"):
        from .openai_compat import OpenAICompatProvider
        return OpenAICompatProvider(cfg)
    if cfg.provider == "vertex":
        from .vertex import VertexProvider
        return VertexProvider(cfg)
    raise ValueError(f"unknown provider '{cfg.provider}' (bedrock, azure_openai, vertex, openai_compat, mock)")
