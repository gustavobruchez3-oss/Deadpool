"""Cérebro do bot: Ollama local ou qualquer endpoint OpenAI-compatible."""
import os

import aiohttp

import remote

MODE = os.getenv("LLM_MODE", "ollama").strip().lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "deepseek-chat")


async def _ollama(system: str, history: list[dict], user_msg: str, max_tokens: int | None) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [{"role": "system", "content": system}, *history, {"role": "user", "content": user_msg}],
    }
    if max_tokens:
        payload["options"] = {"num_predict": max_tokens}
    async with aiohttp.ClientSession() as s:
        async with s.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=aiohttp.ClientTimeout(total=120)) as r:
            r.raise_for_status()
            data = await r.json()
    return data["message"]["content"].strip()


async def _openai(system: str, history: list[dict], user_msg: str, max_tokens: int | None) -> str:
    payload = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "system", "content": system}, *history, {"role": "user", "content": user_msg}],
        "temperature": 0.95,
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    async with aiohttp.ClientSession() as s:
        async with s.post(f"{OPENAI_BASE_URL}/chat/completions", json=payload, headers=headers,
                          timeout=aiohttp.ClientTimeout(total=120)) as r:
            r.raise_for_status()
            data = await r.json()
    return data["choices"][0]["message"]["content"].strip()


async def chat(system: str, history: list[dict], user_msg: str, max_tokens: int | None = None) -> str:
    if remote.enabled():
        return await remote.chat(system, history, user_msg, max_tokens)
    if MODE == "openai":
        return await _openai(system, history, user_msg, max_tokens)
    return await _ollama(system, history, user_msg, max_tokens)
