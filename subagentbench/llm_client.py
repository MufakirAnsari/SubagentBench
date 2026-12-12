"""OpenAI-compatible HTTP client for local llama-server.exe with deterministic timings."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any
import requests


@dataclass
class LLMResponse:
    content: str
    prompt_n: int
    predicted_n: int
    cache_n: int
    prompt_ms: float
    predicted_ms: float
    wall_ms: float
    request_sha256: str


class LlamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:18085", timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 220,
        temperature: float = 0.0,
        seed: int = 42,
        cache_prompt: bool = False,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "cache_prompt": cache_prompt,
        }
        req_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        last_err: Exception | None = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                r = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=self.timeout,
                )
                r.raise_for_status()
                data = r.json()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                content = data["choices"][0]["message"]["content"] or ""
                timings = data.get("timings", {})
                usage = data.get("usage", {})
                return LLMResponse(
                    content=content.strip(),
                    prompt_n=int(timings.get("prompt_n", usage.get("prompt_tokens", 0))),
                    predicted_n=int(timings.get("predicted_n", usage.get("completion_tokens", 0))),
                    cache_n=int(timings.get("cache_n", 0)),
                    prompt_ms=float(timings.get("prompt_ms", 0.0)),
                    predicted_ms=float(timings.get("predicted_ms", 0.0)),
                    wall_ms=wall_ms,
                    request_sha256=req_hash,
                )
            except Exception as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"llama-server chat failed after 3 attempts: {last_err}")
