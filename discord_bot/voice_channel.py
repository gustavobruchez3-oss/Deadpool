"""Escuta o canal de voz, transcreve com Whisper e responde como Deadpool."""
import asyncio
import os
import queue
import re
import threading
import time

import discord
import numpy as np
from discord.ext import voice_recv

import remote

SAMPLE_RATE = 48000
CHANNELS = 2
BYTES_PER_SEC = SAMPLE_RATE * CHANNELS * 2  # s16le, stereo

SILENCE_FLUSH = float(os.getenv("VC_SILENCE", "0.6"))
MIN_UTTER = float(os.getenv("VC_MIN_UTTER", "0.4"))
MAX_UTTER = 25.0
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "3"))
MIN_RMS = 0.0005
DEBUG_SAVE = os.getenv("VOICE_DEBUG_SAVE", "0") == "1"
_TRIGGER_RE = re.compile(
    r"(?<!\w)(?:dead\s*pool|dead\s*pol|ded\s*pool|depool|deadpol|"
    r"d[eé]di(?:\s*pool)?|didi\s*pool|dipool|wade|dead)(?!\w)",
    re.IGNORECASE,
)
_reply_all = os.getenv("VC_REPLY_ALL", "0") == "1"


def set_reply_all(value: bool) -> None:
    """Liga/desliga resposta a tudo na call (False = só responde quando chamam o nome)."""
    global _reply_all
    _reply_all = bool(value)
    os.environ["VC_REPLY_ALL"] = "1" if value else "0"


def is_reply_all() -> bool:
    return _reply_all


_model = None
_model_lock = threading.Lock()
_seen_users: set[int] = set()
_PERSONA: str | None = None


def _add_torch_dll_dir() -> None:
    """ctranslate2 precisa das DLLs de CUDA (cublas/cudnn) que vem no torch."""
    try:
        from pathlib import Path

        import torch

        tlib = str(Path(torch.__file__).resolve().parent / "lib")
        os.add_dll_directory(tlib)
        os.environ["PATH"] = tlib + os.pathsep + os.environ.get("PATH", "")
    except Exception as e:  # noqa: BLE001
        print(f"[voz] aviso dll dir: {e!r}", flush=True)


def get_whisper():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        _add_torch_dll_dir()
        from faster_whisper import WhisperModel

        env_name = os.getenv("WHISPER_MODEL", "").strip()
        device = os.getenv("WHISPER_DEVICE", "auto").strip().lower() or "auto"
        compute = os.getenv("WHISPER_COMPUTE", "").strip()
        if device == "auto":
            # GPU: large-v3-turbo (mais preciso e rápido); CPU: small (large seria inviável).
            attempts = [
                ("cuda", env_name or "large-v3-turbo", compute or "float16"),
                ("cpu", env_name or "small", compute or "int8"),
            ]
        else:
            default_name = "large-v3-turbo" if device == "cuda" else "small"
            attempts = [(device, env_name or default_name, compute or ("float16" if device == "cuda" else "int8"))]
        last_err: Exception | None = None
        for dev, name, ct in attempts:
            try:
                _model = WhisperModel(name, device=dev, compute_type=ct)
                print(f"[voz] whisper {name} carregado em {dev}/{ct}", flush=True)
                return _model
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[voz] whisper falhou em {dev}/{ct} ({name}): {e!r}", flush=True)
        raise RuntimeError(f"não consegui carregar o whisper: {last_err!r}")


def pcm_to_16k(pcm: bytes) -> np.ndarray:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if x.size % 2:
        x = x[:-1]
    x = x.reshape(-1, 2).mean(axis=1) / 32768.0
    if x.size < 3:
        return np.zeros(0, dtype=np.float32)
    # 48k -> 16k com filtro polyphase (o /3 na marra gerava aliasing e piorava o reconhecimento)
    from scipy.signal import resample_poly

    return resample_poly(x, 1, 3).astype(np.float32)


_PT_PROMPT = (
    "Conversa em português do Brasil entre amigos numa call de jogo, com gírias. "
    "Às vezes chamam o bot de Deadpool ou Wade."
)


def _trim_silence(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Corta silêncio do começo/fim por energia em janelas de 20ms (menos alucinação e STT mais rápido)."""
    frame = max(1, int(sr * 0.02))
    n = audio.size // frame
    if n < 2:
        return audio
    chunks = audio[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(chunks.astype(np.float32) ** 2, axis=1))
    thresh = max(0.0004, float(rms.max()) * 0.06)
    active = np.where(rms > thresh)[0]
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)
    pad = int(sr * 0.12)
    start = max(0, int(active[0]) * frame - pad)
    end = min(audio.size, (int(active[-1]) + 1) * frame + pad)
    return audio[start:end].astype(np.float32)


def _preprocess(audio: np.ndarray) -> np.ndarray:
    """Tira rumo/ruído grave e normaliza volume: voz baixinha vira inteligível pro Whisper."""
    from scipy.signal import butter, sosfilt

    if audio.size < 64:
        return audio
    sos = butter(4, 80, btype="highpass", fs=16000, output="sos")
    y = sosfilt(sos, audio).astype(np.float32)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms > 1e-4:
        gain = min(float(os.getenv("VC_NORM_RMS", "0.08")) / rms, float(os.getenv("VC_MAX_GAIN", "12")))
        y = y * gain
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def transcribe(pcm: bytes) -> str:
    audio = pcm_to_16k(pcm)
    if audio.size < 1600:
        return ""
    # gate bem baixo: voz baixinha passa e é normalizada pelo _preprocess (antes 0.002 matava sussurro)
    if float(np.sqrt(np.mean(audio ** 2))) < MIN_RMS:
        return ""
    audio = _trim_silence(audio)
    if audio.size < 800:
        return ""
    audio = _preprocess(audio)
    segs, _ = get_whisper().transcribe(
        audio,
        language="pt",
        vad_filter=True,
        beam_size=WHISPER_BEAM_SIZE,
        initial_prompt=_PT_PROMPT,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        vad_parameters=dict(
            threshold=0.25,
            min_speech_duration_ms=100,
            min_silence_duration_ms=300,
            speech_pad_ms=200,
        ),
    )
    return " ".join(s.text.strip() for s in segs).strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _chop(text: str, limit: int) -> tuple[str, str]:
    """Quebra no último espaço antes do limite; devolve (pedaço, resto)."""
    if len(text) <= limit:
        return text, ""
    cut = text.rfind(" ", 0, limit + 1)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip(",;:"), text[cut:].strip()


def split_for_voice(text: str, max_chars: int = 180, max_parts: int = 3) -> list[str]:
    """Manda a frase inteira de uma vez (prosódia natural — o XTTS já transmite em
    chunks). Só quebra, em fim de frase, se passar de max_chars."""
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) <= max_chars:
        return [t] if t else []
    if max_chars <= 0 or max_parts <= 0:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(t) if s.strip()]
    parts: list[str] = []
    cur = ""
    stop = False
    for s in sents:
        while len(s) > max_chars:
            head, s = _chop(s, max_chars)
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(head)
            if len(parts) >= max_parts:
                stop = True
                break
        if stop:
            break
        if cur and len(cur) + 1 + len(s) > max_chars:
            parts.append(cur)
            cur = s
            if len(parts) >= max_parts:
                stop = True
                break
        else:
            cur = (cur + " " + s).strip()
    if cur and len(parts) < max_parts and not stop:
        parts.append(cur)
    if not parts:
        parts = [_chop(t, max_chars)[0]]
    return [p for p in parts if p] or [t]


def should_reply(text: str) -> bool:
    if _reply_all:
        return True
    return bool(_TRIGGER_RE.search(text or ""))


class UtteranceSink(voice_recv.AudioSink):
    def __init__(self, on_utterance, loop: asyncio.AbstractEventLoop):
        super().__init__()
        self.on_utterance = on_utterance
        self.loop = loop
        self.buffers: dict[int, list] = {}  # uid -> [bytearray, user, first_ts]
        self.last: dict[int, float] = {}
        self._task: asyncio.Task | None = None
        self._lock = threading.Lock()  # write() chega da thread de áudio; tick roda no loop

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data):
        if user is None or user.bot:
            return
        now = time.monotonic()
        uid = user.id
        if uid not in _seen_users:
            _seen_users.add(uid)
            print(f"[vc] recebendo audio de {user.display_name}", flush=True)
        with self._lock:
            if uid not in self.buffers:
                self.buffers[uid] = [bytearray(), user, now]
            self.buffers[uid][0].extend(data.pcm)
            self.last[uid] = now
            if len(self.buffers[uid][0]) > MAX_UTTER * BYTES_PER_SEC:
                self._flush_locked(uid)

    def _flush_locked(self, uid: int) -> None:
        entry = self.buffers.pop(uid, None)
        self.last.pop(uid, None)
        if not entry:
            return
        buf, user, _ = entry
        if len(buf) < MIN_UTTER * BYTES_PER_SEC:
            return
        pcm = bytes(buf)
        if self.loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.on_utterance(user, pcm), self.loop)
        except RuntimeError:
            pass

    def _flush(self, uid: int) -> None:
        with self._lock:
            self._flush_locked(uid)

    def start_tick(self) -> None:
        if self._task is None or self._task.done():
            self._task = self.loop.create_task(self._tick())

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            with self._lock:
                for uid in list(self.buffers):
                    if now - self.last.get(uid, now) >= SILENCE_FLUSH:
                        self._flush_locked(uid)

    def cleanup(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None
        with self._lock:
            self.buffers.clear()
            self.last.clear()


class _StreamSource(discord.AudioSource):
    """AudioSource que toca PCM 48k stereo conforme os chunks do XTTS chegam."""

    FRAME = 3840  # 20ms @ 48k stereo s16le

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._buf = bytearray()
        self._ended = False

    def feed(self, pcm: bytes) -> None:
        if pcm:
            self._q.put(pcm)

    def finish(self) -> None:
        self._q.put(None)

    def read(self) -> bytes:
        while len(self._buf) < self.FRAME and not self._ended:
            try:
                item = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                self._ended = True
                pad = (-len(self._buf)) % self.FRAME
                self._buf.extend(b"\x00" * pad)
                break
            self._buf.extend(item)
        if not self._buf:
            return b""
        out = bytes(self._buf[: self.FRAME])
        del self._buf[: self.FRAME]
        if len(out) < self.FRAME:
            out += b"\x00" * (self.FRAME - len(out))
        return out

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        self._ended = True
        self._q.put(None)


class VoiceBridge:
    """Recebe as falas, transcreve e dispara a resposta do Deadpool no canal."""

    def __init__(self, bot, vc, text_channel):
        self.bot = bot
        self.vc = vc
        self.text_channel = text_channel
        self.history = []
        self.play_lock = asyncio.Lock()
        self.busy = False
        self.pending: tuple[str, str, float] | None = None
        self.loop = asyncio.get_running_loop()
        self.sink = UtteranceSink(self.on_utterance, self.loop)
        self._system = brain_system()
        self._closed = False
        self._start_task: asyncio.Task | None = None

    def start(self) -> None:
        if self._closed:
            return
        self._start_task = self.loop.create_task(self._start())

    async def _start(self) -> None:
        try:
            import voice_recv_dave

            await voice_recv_dave.listen(self.vc, self.sink)
        except Exception as e:  # noqa: BLE001
            print(f"[vc] listen falhou: {e!r}", flush=True)
            try:
                self.vc.listen(self.sink)
            except Exception as e2:  # noqa: BLE001
                print(f"[vc] listen fallback falhou: {e2!r}", flush=True)
                return
        if self._closed:
            return
        self.sink.start_tick()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.pending = None
        if self._start_task and not self._start_task.done():
            self._start_task.cancel()
        try:
            self.sink.cleanup()
        except Exception as e:  # noqa: BLE001
            print(f"[vc] erro no cleanup do sink: {e!r}", flush=True)

    async def on_utterance(self, user, pcm: bytes) -> None:
        t_stt = time.monotonic()
        try:
            if remote.enabled():
                text = await remote.stt(pcm)
            else:
                text = await asyncio.to_thread(transcribe, pcm)
        except Exception as e:  # noqa: BLE001
            print(f"[voz] erro transcrevendo ({user.display_name}): {e!r}", flush=True)
            return
        stt_s = time.monotonic() - t_stt
        audio16 = pcm_to_16k(pcm)
        rms = float(np.sqrt(np.mean(audio16 ** 2))) if audio16.size else 0.0
        peak = float(np.max(np.abs(audio16))) if audio16.size else 0.0
        print(
            f"[voz] {user.display_name} ({len(pcm) / BYTES_PER_SEC:.1f}s rms={rms:.4f} peak={peak:.3f} "
            f"stt={stt_s:.2f}s): {text!r}",
            flush=True,
        )
        if not text or rms < MIN_RMS:
            if DEBUG_SAVE:
                try:
                    import soundfile as sf
                    from pathlib import Path

                    dbg = Path(__file__).resolve().parent / "audio_out" / "voice_debug"
                    dbg.mkdir(parents=True, exist_ok=True)
                    sf.write(str(dbg / f"dbg_{int(time.time() * 1000)}_{user.id}.wav"), audio16, 16000)
                except Exception:  # noqa: BLE001
                    pass
            return
        if not should_reply(text):
            return
        try:
            await self.respond(text, user.display_name)
        except Exception as e:  # noqa: BLE001
            print(f"[vc] erro respondendo a {user.display_name}: {e!r}", flush=True)

    async def respond(self, text: str, speaker: str) -> None:
        import brain
        import voice

        if self._closed:
            return
        if self.busy:
            # guarda só a fala mais recente; quando a resposta atual terminar, ele responde essa
            self.pending = (text, speaker, time.monotonic())
            return
        self.busy = True
        t0 = time.monotonic()
        try:
            prompt = f"{speaker} disse na call: {text}"
            system = (
                self._system
                + "\n\n(Você está numa call de voz. Responda em UMA frase curta, no máximo 10 palavras, "
                "em voz alta, afiada e sem freio. Sem emojis, sem marcas de markdown.)"
            )
            reply = (await brain.chat(system, self.history, prompt, max_tokens=32) or "").strip()
            print(f"[vc] cérebro respondeu em {time.monotonic() - t0:.1f}s", flush=True)
            # limpa markdown/emoji antes de mandar pro XTTS (evita ler "**" e ícones)
            reply = voice.clean_text(reply)
            if not reply:
                print("[vc] resposta vazia do cérebro — não vou falar nada", flush=True)
                return
            spoken = split_for_voice(reply)
            if not spoken:
                return
            reply_short = " ".join(spoken)
            self.history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply_short}]
            if len(self.history) > 16:
                del self.history[:-16]

            # Posta no chat em background pra não atrasar o início da fala.
            if self.text_channel:
                self.loop.create_task(self._post_text(speaker, text, reply_short))

            async with self.play_lock:
                await self._speak(spoken)
            print(f"[vc] resposta completa em {time.monotonic() - t0:.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[vc] erro no cérebro/fala: {e!r}", flush=True)
        finally:
            self.busy = False
            pending, self.pending = self.pending, None
            if pending and not self._closed and time.monotonic() - pending[2] < 6.0:
                self.loop.create_task(self.respond(pending[0], pending[1]))

    async def _post_text(self, speaker: str, text: str, reply_short: str) -> None:
        try:
            if self.text_channel:
                await self.text_channel.send(f"**{speaker}:** {text}\n**Deadpool:** {reply_short}")
        except Exception as e:  # noqa: BLE001
            print(f"[vc] falha ao postar texto: {e!r}", flush=True)

    async def speak(self, text: str) -> None:
        """Fala um texto qualquer na call (usado pelo /falar), com a mesma trava de reprodução."""
        import voice

        cleaned = voice.clean_text(text)
        parts = split_for_voice(cleaned, max_chars=220, max_parts=4)
        if not parts:
            raise ValueError("texto vazio")
        async with self.play_lock:
            await self._speak(parts)

    def _stop_audio(self) -> None:
        try:
            if self.vc.is_playing():
                self.vc.stop()
        except Exception:  # noqa: BLE001
            pass

    async def _wait_playback(self, parts: list[str]) -> bool:
        deadline = time.monotonic() + max(30.0, sum(len(p) for p in parts) * 0.25 + 20.0)
        while self.vc.is_playing() and self.vc.is_connected() and not self._closed:
            if time.monotonic() >= deadline:
                print("[vc] playback passou do tempo limite — cortando", flush=True)
                self._stop_audio()
                return False
            await asyncio.sleep(0.05)
        if self._closed or not self.vc.is_connected():
            return False
        return True

    async def _speak(self, parts: list[str]) -> None:
        """Streaming: XTTS solta chunks e o Discord toca na hora, sem esperar a frase inteira."""
        import voice

        print(f"[vc] falando: {' '.join(parts)!r}", flush=True)
        if self._closed or not self.vc.is_connected():
            print("[vc] não tô conectado na call — fala abortada", flush=True)
            return
        t_synth = time.monotonic()
        src = _StreamSource()
        errs: list[BaseException] = []

        if remote.enabled():
            async def pump() -> None:
                try:
                    async for chunk in remote.tts_stream(parts):
                        src.feed(chunk)
                except Exception as e:  # noqa: BLE001
                    errs.append(e)
                finally:
                    src.finish()

            pump_task = asyncio.create_task(pump())
            playback_ok = False
            try:
                self.vc.play(src)
                playback_ok = await self._wait_playback(parts)
            except Exception as e:  # noqa: BLE001
                errs.append(e)
            if not playback_ok and not pump_task.done():
                pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
            if not errs:
                if playback_ok:
                    print(f"[vc] fala concluida em {time.monotonic() - t_synth:.1f}s", flush=True)
                else:
                    print("[vc] fala interrompida antes do fim", flush=True)
                return
            print(f"[vc] stream remoto falhou ({errs[0]!r}), fallback arquivo", flush=True)
            for i, p in enumerate(parts):
                try:
                    wav = await voice.synthesize(p, tag=f"vc_{int(time.time() * 1000)}_{i}")
                    await self._play(wav)
                except Exception as e:  # noqa: BLE001
                    print(f"[vc] tts falhou na frase {i}: {e!r}", flush=True)
            return

        if voice.TTS_MODE != "xtts":
            # TTS_MODE=edge no modo local: sintetiza arquivo e toca, sem mexer no XTTS.
            for i, p in enumerate(parts):
                try:
                    wav = await voice.synthesize(p, tag=f"vc_{int(time.time() * 1000)}_{i}")
                    await self._play(wav)
                except Exception as e:  # noqa: BLE001
                    print(f"[vc] tts falhou na frase {i}: {e!r}", flush=True)
            return

        def _to_pcm48(y) -> bytes:
            peak = float(np.max(np.abs(y))) if y.size else 0.0
            if peak > 0.92:
                y = y * (0.92 / peak)
            s = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
            return np.repeat(s, 2).tobytes()  # mono -> stereo LRLR

        stop_flag = threading.Event()

        def producer() -> None:
            try:
                import clone_tts
                import voice_fx

                first = True
                up = voice_fx.UpSampler2x()  # estado contínuo entre frases: sem clique na emenda
                for p in parts:
                    if stop_flag.is_set():
                        break
                    for ch in clone_tts.stream(p):
                        if stop_flag.is_set():
                            break
                        if first:
                            print(f"[vc] 1o chunk de audio em {time.monotonic() - t_synth:.2f}s", flush=True)
                            first = False
                        src.feed(_to_pcm48(up.process(ch)))
            except Exception as e:  # noqa: BLE001
                errs.append(e)
            finally:
                src.finish()

        prod = asyncio.create_task(asyncio.to_thread(producer))
        playback_ok = False
        try:
            self.vc.play(src)
            playback_ok = await self._wait_playback(parts)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
        if not playback_ok:
            stop_flag.set()
        try:
            await prod
        except asyncio.CancelledError:
            stop_flag.set()
        if errs:
            print(f"[vc] streaming falhou ({errs[0]!r}), fallback arquivo", flush=True)
            for i, p in enumerate(parts):
                try:
                    wav = await voice.synthesize(p, tag=f"vc_{int(time.time() * 1000)}_{i}")
                    await self._play(wav)
                except Exception as e:  # noqa: BLE001
                    print(f"[vc] tts falhou na frase {i}: {e!r}", flush=True)
        else:
            if playback_ok:
                print(f"[vc] fala concluida em {time.monotonic() - t_synth:.1f}s", flush=True)
            else:
                print("[vc] fala interrompida antes do fim", flush=True)

    async def _play(self, wav) -> None:
        while self.vc.is_playing() and self.vc.is_connected() and not self._closed:
            await asyncio.sleep(0.1)
        if self._closed or not self.vc.is_connected():
            return
        self.vc.play(discord.FFmpegPCMAudio(str(wav)))
        deadline = time.monotonic() + 180.0
        while self.vc.is_playing() and self.vc.is_connected() and not self._closed:
            if time.monotonic() >= deadline:
                self._stop_audio()
                break
            await asyncio.sleep(0.1)


def brain_system() -> str:
    global _PERSONA
    if _PERSONA is None:
        from pathlib import Path

        _PERSONA = (Path(__file__).resolve().parent / "persona_deadpool_full.txt").read_text(encoding="utf-8")
    return _PERSONA
