"""Cérebro do bot: endpoint OpenAI-compatible (DeepSeek por padrão).

No modo híbrido as chamadas são encaminhadas pro worker GPU via remote.chat().
"""
import asyncio
import os

import aiohttp

import remote

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip().rstrip("/")
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
MODEL = os.getenv("OPENAI_MODEL", "deepseek-chat").strip()
TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.95"))
TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "120"))
MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "0"))
RETRIES = max(0, int(os.getenv("OPENAI_RETRIES", "1")))
RETRY_DELAY = max(0.0, float(os.getenv("OPENAI_RETRY_DELAY", "0.8")))
_RETRY_STATUSES = {429, 500, 502, 503, 504}

_session: aiohttp.ClientSession | None = None


class BrainError(RuntimeError):
    """Falha ao falar com o endpoint do cérebro."""


def configured() -> bool:
    """True quando dá pra chamar o LLM localmente (sem depender do worker)."""
    return bool(BASE_URL and API_KEY and MODEL)


def _get_session() -> aiohttp.ClientSession:
    global _session
    if _session is None or _session.closed:
        timeout = aiohttp.ClientTimeout(total=TIMEOUT, connect=15)
        _session = aiohttp.ClientSession(timeout=timeout)
    return _session


async def close() -> None:
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None


def _sanitize_history(history: list[dict]) -> list[dict]:
    out = []
    for msg in history or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            out.append({"role": role, "content": content})
    return out


async def chat(
    system: str,
    history: list[dict],
    user_msg: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    if remote.enabled():
        return await remote.chat(system, history, user_msg, max_tokens)
    if not configured():
        raise BrainError("OPENAI_API_KEY ausente no .env (ou configure REMOTE_WORKER_URL)")
    user_msg = (user_msg or "").strip()
    if not user_msg:
        raise ValueError("mensagem vazia")

    payload: dict = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system or ""},
            *_sanitize_history(history),
            {"role": "user", "content": user_msg},
        ],
        "temperature": TEMPERATURE if temperature is None else temperature,
    }
    tokens = max_tokens if max_tokens is not None else (MAX_TOKENS or None)
    if tokens:
        payload["max_tokens"] = int(tokens)

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    data = await _post_chat(payload, headers)

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise BrainError(f"resposta inesperada do LLM: {str(data)[:200]}") from e
    if not isinstance(content, str) or not content.strip():
        raise BrainError("LLM devolveu resposta vazia")
    return content.strip()


async def _post_chat(payload: dict, headers: dict) -> dict:
    """POST com retry curto em 429/5xx/timeout/rede; erro 4xx não-retentável sobe direto."""
    last_err: BrainError | None = None
    for attempt in range(RETRIES + 1):
        try:
            async with _get_session().post(
                f"{BASE_URL}/chat/completions", json=payload, headers=headers
            ) as r:
                if r.status >= 400:
                    body = (await r.text())[:300]
                    err = BrainError(f"LLM HTTP {r.status}: {body}")
                    if r.status not in _RETRY_STATUSES or attempt >= RETRIES:
                        raise err
                    last_err = err
                else:
                    try:
                        return await r.json()
                    except Exception as e:  # noqa: BLE001
                        raise BrainError(f"resposta inválida do LLM: {e!r}") from e
        except BrainError:
            raise
        except (aiohttp.ClientError, TimeoutError) as e:
            last_err = BrainError(f"falha ao conectar no LLM ({BASE_URL}): {e!r}")
            if attempt >= RETRIES:
                raise last_err from e
        if attempt < RETRIES and RETRY_DELAY:
            await asyncio.sleep(RETRY_DELAY * (attempt + 1))
    raise last_err or BrainError("falha desconhecida no LLM")
