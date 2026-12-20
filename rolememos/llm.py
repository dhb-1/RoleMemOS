"""OpenAI 兼容异步 LLM 客户端（默认 DeepSeek）。"""
from __future__ import annotations

import asyncio
import json
import time

import httpx

from .config import ApiConfig


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: ApiConfig):
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.timeout, connect=20.0),
            headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
        )
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0
        self.errors = 0
        self._sem = asyncio.Semaphore(max(1, cfg.max_retries))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, messages: list[dict], *, json_mode: bool = True,
                   temperature: float | None = None, max_tokens: int | None = None) -> dict:
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            t0 = time.time()
            try:
                resp = await self._client.post("/chat/completions", json=payload)
                if resp.status_code >= 400:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
                usage = data.get("usage", {})
                self.calls += 1
                self.total_prompt_tokens += usage.get("prompt_tokens", 0)
                self.total_completion_tokens += usage.get("completion_tokens", 0)
                content = data["choices"][0]["message"]["content"]
                return {
                    "content": content,
                    "usage": usage,
                    "latency": time.time() - t0,
                    "model": data.get("model", self.cfg.model),
                }
            except Exception as e:  # noqa: BLE001 - 网络/解析错误统一重试
                last_err = e
                self.errors += 1
                await asyncio.sleep(0.6 * (attempt + 1))
        raise LLMError(f"LLM 调用失败: {last_err}")

    async def chat_json(self, messages: list[dict], **kw) -> tuple[dict, dict]:
        res = await self.chat(messages, json_mode=True, **kw)
        content = (res["content"] or "").strip()
        obj = _parse_json(content)
        res["parsed"] = obj
        return obj, res


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 兜底：截取首个 { 到末个 }
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j != -1 and j > i:
        try:
            obj = json.loads(text[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}
