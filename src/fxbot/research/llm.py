"""OpenAI-compatible chat client for the analyst nodes.

Works with any endpoint that implements /chat/completions: OpenAI, OpenRouter,
llama.cpp, vLLM, and Ollama's OpenAI shim at http://127.0.0.1:11434/v1.

Deliberately NOT called per-tick. One call per pair per day, with the features
precomputed in Python. An LLM in the tick path is slow, unreproducible, and
expensive, and it is the single most common way these projects die.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from fxbot.config import LLMSettings, Settings


class LLMError(RuntimeError):
    pass


def complete_json(
    system: str,
    user: str,
    *,
    settings: LLMSettings | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> dict[str, Any]:
    """Ask for a JSON object back. Returns parsed dict.

    temperature=0.0 by default: a research log you cannot reproduce is not a
    research log.
    """
    cfg = settings or Settings.load().llm
    if not cfg.configured:
        raise LLMError(
            "no OPENAI_API_KEY / OPENAI_BASE_URL configured. "
            "Set them in .env, or point OPENAI_BASE_URL at Ollama's OpenAI shim."
        )

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg.model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    response = httpx.post(url, json=payload, headers=headers, timeout=cfg.timeout_seconds)
    if response.status_code >= 400:
        raise LLMError(f"{url} -> {response.status_code}: {response.text[:300]}")

    body = response.json()
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"malformed response: {json.dumps(body)[:300]}") from exc

    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise LLMError(f"model did not return JSON: {content[:300]!r}") from exc
