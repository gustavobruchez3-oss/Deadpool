"""Worker GPU do Deadpool — modo híbrido.

Roda na máquina COM GPU (em casa). O bot leve no VPS fala com ele por HTTP
através do Tailscale. Endpoints: /health, /stt, /brain, /tts, /tts_stream.
"""
import asyncio
import os
import queue
import sys
import threading
import time
from pathlib import Path

from aiohttp import web

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # voz_deadpool/
BOT = ROOT / "discord_bot"
for p in (str(ROOT), str(BOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dotenv import load_dotenv

load_dotenv(BOT / ".env", override=False)
# No worker tudo roda local — nunca deixa o modo remoto ligar por engano.
os.environ.pop("REMOTE_WORKER_URL", None)

KEY = os.getenv("WORKER_KEY", "deadpool-chave-troque")
HOST = os.getenv("WORKER_HOST", "0.0.0.0")
PORT = int(os.getenv("WORKER_PORT", "8787"))
WARMUP = os.getenv("WORKER_WARMUP", "1") == "1"

import numpy as np

import brain
import clone_tts
import voice_channel as vcmod


def _auth(request: web.Request) -> None:
    if request.headers.get("X-Worker-Key", "") != KEY:
        raise web.HTTPUnauthorized(text="chave errada")


async def health(request: web.Request) -> web.Response:
    _auth(request)
    return web.json_response({"ok": True})


async def stt(request: web.Request) -> web.Response:
    _auth(request)
    pcm = await request.read()
    text = await asyncio.to_thread(vcmod.transcribe, pcm)
    return web.json_response({"text": text})


async def brain_route(request: web.Request) -> web.Response:
    _auth(request)
    data = await request.json()
    reply = await brain.chat(
        data.get("system", ""),
        data.get("history") or [],
        data["user"],
        data.get("max_tokens"),
    )
    return web.json_response({"reply": reply})


async def tts(request: web.Request) -> web.Response:
    _auth(request)
    data = await request.json()
    out = BOT / "audio_out" / f"w_{int(time.time() * 1000)}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(clone_tts.synthesize, data["text"], str(out))
    payload = out.read_bytes()
    try:
        out.unlink()
    except OSError:
        pass
    return web.Response(body=payload, content_type="audio/wav")


def _to_pcm48(y) -> bytes:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.92:
        y = y * (0.92 / peak)
    s = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    return np.repeat(s, 2).tobytes()  # mono -> stereo LRLR


async def tts_stream(request: web.Request) -> web.StreamResponse:
    _auth(request)
    data = await request.json()
    parts = data.get("parts") or []
    resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
    await resp.prepare(request)

    out: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            import voice_fx

            for p in parts:
                up = voice_fx.UpSampler2x()
                for ch in clone_tts.stream(p):
                    out.put(_to_pcm48(up.process(ch)))
        except Exception as e:  # noqa: BLE001
            out.put(e)
        finally:
            out.put(None)

    threading.Thread(target=run, daemon=True).start()
    loop = asyncio.get_running_loop()
    while True:
        item = await loop.run_in_executor(None, out.get)
        if item is None:
            break
        if isinstance(item, Exception):
            print(f"[worker] tts_stream erro: {item!r}", flush=True)
            break
        try:
            await resp.write(item)
        except ConnectionResetError:
            break
    try:
        await resp.write_eof()
    except Exception:
        pass
    return resp


async def _warm() -> None:
    if not WARMUP:
        return

    def run() -> None:
        t = time.monotonic()
        try:
            vcmod.get_whisper()
            print(f"[worker] whisper pronto em {time.monotonic() - t:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[worker] warmup whisper falhou: {e!r}", flush=True)
        t = time.monotonic()
        try:
            clone_tts.warmup()
            print(f"[worker] xtts pronto em {time.monotonic() - t:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[worker] warmup xtts falhou: {e!r}", flush=True)

    await asyncio.to_thread(run)


async def main() -> None:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/stt", stt)
    app.router.add_post("/brain", brain_route)
    app.router.add_post("/tts", tts)
    app.router.add_post("/tts_stream", tts_stream)

    async def _on_startup(app: web.Application) -> None:
        app["warm_task"] = asyncio.create_task(_warm())

    app.on_startup.append(_on_startup)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, HOST, PORT)
    await site.start()
    print(f"[worker] ouvindo em http://{HOST}:{PORT}", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
