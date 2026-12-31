"""Worker GPU do Deadpool — modo híbrido.

Roda na máquina COM GPU (em casa). O bot leve no VPS fala com ele por HTTP
através do Tailscale. Endpoints: /health, /stt, /brain, /tts, /tts_stream.
"""
import asyncio
import hmac
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

from aiohttp import web

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # Deadpool/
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
MAX_TTS_CHARS = int(os.getenv("WORKER_MAX_TTS_CHARS", "2000"))
MAX_PARTS = 6
MAX_STT_BYTES = 24 * 1024 * 1024
_warm_done = False

import numpy as np

import brain
import clone_tts
import voice_channel as vcmod


def _auth(request: web.Request) -> None:
    got = request.headers.get("X-Worker-Key", "")
    if not hmac.compare_digest(got.encode("utf-8"), KEY.encode("utf-8")):
        raise web.HTTPUnauthorized(text="chave errada")


async def _json(request: web.Request) -> dict:
    try:
        data = await request.json()
    except Exception as e:  # noqa: BLE001
        raise web.HTTPBadRequest(text="json inválido") from e
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text="json inválido")
    return data


def _clean_parts(raw) -> list[str]:
    if not isinstance(raw, list):
        return []
    parts = [p.strip() for p in raw if isinstance(p, str) and p.strip()]
    parts = parts[:MAX_PARTS]
    total = 0
    out = []
    for p in parts:
        if total >= MAX_TTS_CHARS:
            break
        room = MAX_TTS_CHARS - total
        if len(p) > room:
            p = p[:room].rsplit(" ", 1)[0] or p[:room]
        out.append(p)
        total += len(p)
    return out


async def health(request: web.Request) -> web.Response:
    _auth(request)
    return web.json_response({"ok": True, "warm": _warm_done})


async def stt(request: web.Request) -> web.Response:
    _auth(request)
    if request.content_length is not None and request.content_length > MAX_STT_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_STT_BYTES, actual_size=request.content_length)
    pcm = await request.read()
    if len(pcm) > MAX_STT_BYTES:
        raise web.HTTPRequestEntityTooLarge(max_size=MAX_STT_BYTES, actual_size=len(pcm))
    if not pcm:
        return web.json_response({"text": ""})
    text = await asyncio.to_thread(vcmod.transcribe, pcm)
    return web.json_response({"text": text})


async def brain_route(request: web.Request) -> web.Response:
    _auth(request)
    data = await _json(request)
    user = data.get("user")
    if not isinstance(user, str) or not user.strip():
        return web.json_response({"error": "user obrigatório"}, status=400)
    history = data.get("history") or []
    if not isinstance(history, list):
        history = []
    history = [
        {"role": h["role"], "content": h["content"]}
        for h in history
        if isinstance(h, dict)
        and h.get("role") in ("user", "assistant")
        and isinstance(h.get("content"), str)
    ][-16:]
    system = data.get("system") or ""
    max_tokens = data.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        max_tokens = None
    try:
        reply = await brain.chat(str(system), history, user.strip(), max_tokens)
    except Exception as e:  # noqa: BLE001
        print(f"[worker] brain erro: {e!r}", flush=True)
        return web.json_response({"error": str(e)[:300]}, status=502)
    return web.json_response({"reply": reply})


async def tts(request: web.Request) -> web.Response:
    _auth(request)
    data = await _json(request)
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return web.json_response({"error": "text obrigatório"}, status=400)
    text = text.strip()
    if len(text) > MAX_TTS_CHARS:
        return web.json_response({"error": f"texto grande demais (máx. {MAX_TTS_CHARS})"}, status=413)
    out_dir = BOT / "audio_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"w_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.wav"
    try:
        await asyncio.to_thread(clone_tts.synthesize, text, str(out))
        payload = out.read_bytes()
    finally:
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
    data = await _json(request)
    parts = _clean_parts(data.get("parts"))
    if not parts:
        return web.json_response({"error": "parts obrigatório"}, status=400)

    resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
    await resp.prepare(request)

    out: queue.Queue = queue.Queue()
    stop = threading.Event()

    def run() -> None:
        try:
            import voice_fx

            up = voice_fx.UpSampler2x()  # estado contínuo entre partes
            for p in parts:
                if stop.is_set():
                    break
                for ch in clone_tts.stream(p):
                    if stop.is_set():
                        break
                    out.put(_to_pcm48(up.process(ch)))
        except Exception as e:  # noqa: BLE001
            out.put(e)
        finally:
            out.put(None)

    threading.Thread(target=run, daemon=True).start()
    loop = asyncio.get_running_loop()
    try:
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
                stop.set()
                break
    except asyncio.CancelledError:
        stop.set()
        raise
    finally:
        try:
            await resp.write_eof()
        except Exception:  # noqa: BLE001
            pass
    return resp


async def _warm() -> None:
    global _warm_done
    if not WARMUP:
        _warm_done = True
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

    try:
        await asyncio.to_thread(run)
    finally:
        _warm_done = True


async def main() -> None:
    if KEY == "deadpool-chave-troque":
        print("[worker] AVISO: WORKER_KEY está com o valor padrão — troque no .env", flush=True)
    if not brain.configured():
        print("[worker] AVISO: OPENAI_API_KEY ausente — /brain vai falhar", flush=True)

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/stt", stt)
    app.router.add_post("/brain", brain_route)
    app.router.add_post("/tts", tts)
    app.router.add_post("/tts_stream", tts_stream)

    async def _on_startup(app: web.Application) -> None:
        app["warm_task"] = asyncio.create_task(_warm())

    async def _on_cleanup(app: web.Application) -> None:
        task = app.get("warm_task")
        if task and not task.done():
            task.cancel()
        await brain.close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, HOST, PORT)
    await site.start()
    print(f"[worker] ouvindo em http://{HOST}:{PORT}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
