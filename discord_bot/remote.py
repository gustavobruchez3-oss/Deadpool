"""Cliente HTTP pro worker GPU do modo híbrido (REMOTE_WORKER_URL).

Se REMOTE_WORKER_URL estiver definido, o bot roda leve (VPS) e manda
transcrição, cérebro e TTS pro worker que roda na máquina com GPU.
"""
import os

import aiohttp

BASE = os.getenv("REMOTE_WORKER_URL", "").strip().rstrip("/")
KEY = os.getenv("WORKER_KEY", "")

_session: aiohttp.ClientSession | None = None


def enabled() -> bool:
    return bool(BASE)


def _get_session() -> aiohttp.ClientSession:
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession()
    return _session


async def close() -> None:
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None


def _headers(extra: dict | None = None) -> dict:
    h = {"X-Worker-Key": KEY}
    if extra:
        h.update(extra)
    return h


async def _check(r: aiohttp.ClientResponse) -> None:
    if r.status < 400:
        return
    try:
        body = (await r.text())[:300]
    except Exception:  # noqa: BLE001
        body = ""
    raise RuntimeError(f"worker HTTP {r.status}: {body}")


async def health() -> bool:
    """True quando o worker responde e já terminou o warmup (workers antigos não têm 'warm')."""
    try:
        async with _get_session().get(
            f"{BASE}/health", headers=_headers(), timeout=aiohttp.ClientTimeout(total=5)
        ) as r:
            if r.status != 200:
                return False
            try:
                data = await r.json()
            except Exception:  # noqa: BLE001
                return True
            return bool(data.get("warm", True))
    except Exception:  # noqa: BLE001
        return False


async def stt(pcm: bytes) -> str:
    async with _get_session().post(
        f"{BASE}/stt",
        data=pcm,
        headers=_headers({"Content-Type": "application/octet-stream"}),
        timeout=aiohttp.ClientTimeout(total=60),
    ) as r:
        await _check(r)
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
    async with _get_session().post(
        f"{BASE}/brain",
        json=payload,
        headers=_headers(),
        timeout=aiohttp.ClientTimeout(total=120),
    ) as r:
        await _check(r)
        data = await r.json()
    return (data.get("reply") or "").strip()


async def synthesize(text: str, out_path: str) -> None:
    async with _get_session().post(
        f"{BASE}/tts",
        json={"text": text},
        headers=_headers(),
        timeout=aiohttp.ClientTimeout(total=120),
    ) as r:
        await _check(r)
        data = await r.read()
    with open(out_path, "wb") as f:
        f.write(data)


async def tts_stream(parts: list[str]):
    """Async generator: yield de chunks PCM 48k stereo s16le prontos pro Discord."""
    async with _get_session().post(
        f"{BASE}/tts_stream",
        json={"parts": parts},
        headers=_headers(),
        timeout=aiohttp.ClientTimeout(total=120, sock_read=60),
    ) as r:
        await _check(r)
        async for chunk in r.content.iter_chunked(3840 * 4):
            if chunk:
                yield chunk
