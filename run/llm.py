"""
LLM caller -- thin async httpx wrapper for OpenAI-compatible chat APIs.

Supports Kimi (primary) and Minimax (fallback).
Auto-retries on 5xx / timeout, then falls over to the backup provider.

Usage:
    llm = LLMCaller(cfg.llm)
    text = await llm.call("Analyze this signal...")
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import httpx

from renzero_brain.run.config import LLMConfig

_log = logging.getLogger(__name__)


class LLMError(Exception):
    """All LLM provider failures."""


class LLMCaller:

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        self._provider_registry: dict = {}
        self._build_registry()

    def _build_registry(self) -> None:
        for name, (base_attr, key_attr, default_model) in {
            "minimax":   ("minimax_base_url",   "minimax_api_key",  "MiniMax-Text-01"),
            "kimi":      ("kimi_base_url",       "kimi_api_key",     "moonshot-v1-8k"),
            "anthropic": ("anthropic_base_url",  "anthropic_api_key","claude-sonnet-4-20250514"),
            "openai":    ("openai_base_url",     "openai_api_key",   "gpt-4o"),
            "custom":    ("custom_base_url",     "custom_api_key",   ""),
        }.items():
            key  = getattr(self._cfg, key_attr, "")
            base = getattr(self._cfg, base_attr, "")
            if key and base:
                model = (self._cfg.custom_model if name == "custom"
                         else getattr(self._cfg, f"{name}_model", default_model)
                         if hasattr(self._cfg, f"{name}_model") else default_model)
                self._provider_registry[name] = {
                    "name": name, "base": base, "key": key,
                    "model": model or default_model, "fails": 0,
                }
        if not self._provider_registry:
            raise LLMError(
                "No LLM providers configured.\n"
                "Set minimax_api_key in config.toml or RZB_MINIMAX_KEY env var."
            )

    def _providers_for_role(self, role: str) -> list:
        try:
            pname, pmodel, _, _ = self._cfg.model_for_role(role)
        except Exception:
            return list(self._provider_registry.values())
        result = []
        if pname in self._provider_registry:
            p = dict(self._provider_registry[pname])
            p["model"] = pmodel
            result.append(p)
        for n, p in self._provider_registry.items():
            if n != pname:
                result.append(dict(p))
        return result or list(self._provider_registry.values())


    async def call(
        self,
        prompt: str,
        *,
        system: str = "You are an AI infrastructure analyst. Always respond with valid JSON only.",
        timeout: Optional[float] = None,
        max_tokens: int = 4096,
        role: str = "standard",
    ) -> str:
        """
        Call the appropriate provider for the given model role.
        role: "critical" | "standard" | "fast"
        Falls back to other providers on transient failures.
        """
        timeout  = timeout or self._cfg.timeout_sec
        ordered  = sorted(self._providers_for_role(role), key=lambda p: p.get("fails", 0))
        last_err: Optional[Exception] = None

        for provider in ordered:
            for attempt in range(self._cfg.max_retries + 1):
                try:
                    text = await self._call_one(
                        provider, prompt, system, timeout, max_tokens,
                    )
                    provider["fails"] = max(0, provider.get("fails", 0) - 1)
                    return text
                except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                    last_err = exc
                    provider["fails"] += 1
                    _log.warning(
                        "LLM %s attempt %d/%d failed: %s",
                        provider["name"], attempt + 1,
                        self._cfg.max_retries + 1, exc,
                    )
                    if attempt < self._cfg.max_retries:
                        import asyncio
                        await asyncio.sleep(2 ** attempt)

        raise LLMError(
            f"All LLM providers failed. Last error: {last_err}"
        )

    @staticmethod
    async def _call_one(
        provider: dict, prompt: str, system: str,
        timeout: float, max_tokens: int,
    ) -> str:
        url = provider["base"].rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider['key']}",
            "Content-Type":  "application/json",
        }
        body = {
            "model": provider["model"],
            "messages": [
                {"role": "system",  "content": system},
                {"role": "user",    "content": prompt},
            ],
            "max_tokens":   max_tokens,
            "temperature":  0.3,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected response format from {provider['name']}: {data}") from exc
