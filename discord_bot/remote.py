"""Cliente HTTP pro worker GPU do modo híbrido (REMOTE_WORKER_URL).

Se REMOTE_WORKER_URL estiver definido, o bot roda leve (VPS) e manda
transcrição, cérebro e TTS pro worker que roda na máquina com GPU.
"""
import os

import aiohttp

BASE = os.getenv("REMOTE_WORKER_URL", "").strip().rstrip("/")
KEY = os.getenv("WORKER_KEY", "")


def enabled() -> bool:
    return bool(BASE)


def _headers(extra: dict | None = None) -> dict:
    h = {"X-Worker-Key": KEY}
    if extra:
        h.update(extra)
    return h


async def health() -> bool:
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{BASE}/health", headers=_headers(), timeout=aiohttp.ClientTimeout(total=5)
            ) as r:
                return r.status == 200
    except Exception:
        return False


async def stt(pcm: bytes) -> str:
    async with aiohttp.ClientSession() as s:
        async with s.post(
            f"{BASE}/stt",
            data=pcm,
            headers=_headers({"Content-Type": "application/octet-stream"}),
            timeout=aiohttp.ClientTimeout(total=60),
        ) as r:
            r.raise_for_status()
            data = await r.json()
    return (data.get("text") or "").strip()


async def chat(
    system: str, history: list[dict], user_msg: str, max_tokens: int | None = None
) -> str:
    payload = {
        "system": system,
        "history": history,
        "user": user_msg,
        "max_tokens": max_tokens,
    }
    async with aiohttp.ClientSession() as s:
        async with s.post(
            f"{BASE}/brain",
            json=payload,
            headers=_headers(),
            timeout=aiohttp.ClientTimeout(total=120),
        ) as r:
            r.raise_for_status()
            data = await r.json()
    return (data.get("reply") or "").strip()


async def synthesize(text: str, out_path: str) -> None:
    async with aiohttp.ClientSession() as s:
        async with s.post(
            f"{BASE}/tts",
            json={"text": text},
            headers=_headers(),
            timeout=aiohttp.ClientTimeout(total=120),
        ) as r:
            r.raise_for_status()
            data = await r.read()
    with open(out_path, "wb") as f:
        f.write(data)


async def tts_stream(parts: list[str]):
    """Async generator: yield de chunks PCM 48k stereo s16le prontos pro Discord."""
    async with aiohttp.ClientSession() as s:
        async with s.post(
            f"{BASE}/tts_stream",
            json={"parts": parts},
            headers=_headers(),
            timeout=aiohttp.ClientTimeout(total=120, sock_read=60),
        ) as r:
            r.raise_for_status()
            async for chunk in r.content.iter_chunked(3840 * 4):
                if chunk:
                    yield chunk
