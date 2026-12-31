"""TTS do bot: clone XTTS (clonado) com fallback pro edge-tts."""
import asyncio
import os
import re
import sys
import time
from pathlib import Path

import remote

TTS_VOICE = os.getenv("TTS_VOICE", "pt-BR-AntonioNeural")
TTS_MODE = os.getenv("TTS_MODE", "xtts").strip().lower()
MAX_TTS_CHARS = int(os.getenv("TTS_MAX_CHARS", "600"))
OUT_TTL = float(os.getenv("VOICE_OUT_TTL", "3600"))
OUT_DIR = Path(os.getenv("VOICE_OUT_DIR", Path(__file__).parent / "audio_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

_MD = re.compile(r"[*_`#>~\[\]()]")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    t = _EMOJI.sub("", text)
    t = _MD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def _cleanup_old_files() -> None:
    """Remove wavs antigos pra não encher o disco (o Docker usa volume)."""
    cutoff = time.time() - OUT_TTL
    try:
        for p in OUT_DIR.glob("*.wav"):
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
    except OSError as e:
        print(f"[voice] falha limpando audio_out: {e!r}", flush=True)


def _safe_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", tag) or "msg"


def warmup_sync() -> None:
    """Deixa o XTTS carregado (modelo + latentes do speaker) antes da primeira fala."""
    parent = str(Path(__file__).resolve().parent.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import clone_tts

    clone_tts.warmup()


async def _edge_tts(text: str, path: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text, TTS_VOICE)
    await comm.save(str(path))


def _xtts(text: str, path: str) -> None:
    parent = str(Path(__file__).resolve().parent.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import clone_tts

    clone_tts.synthesize(text, path)


async def synthesize(text: str, tag: str = "msg") -> Path:
    text = clean_text(text)
    if not text:
        raise ValueError("texto vazio")
    if len(text) > MAX_TTS_CHARS:
        text = text[:MAX_TTS_CHARS].rsplit(" ", 1)[0] or text[:MAX_TTS_CHARS]
    _cleanup_old_files()
    out = OUT_DIR / f"{_safe_tag(tag)}.wav"
    last_err: Exception | None = None

    if remote.enabled():
        try:
            await remote.synthesize(text, str(out))
            if out.exists() and out.stat().st_size > 1000:
                return out
            last_err = RuntimeError("worker devolveu wav vazio")
        except Exception as e:  # noqa: BLE001
            last_err = e
        print(f"[voice] worker tts falhou ({last_err!r}), tentando fallback", flush=True)

    if TTS_MODE == "xtts":
        try:
            await asyncio.to_thread(_xtts, text, str(out))
            if out.exists() and out.stat().st_size > 1000:
                return out
            last_err = RuntimeError("xtts devolveu wav vazio")
        except Exception as e:  # noqa: BLE001
            last_err = e
        print(f"[voice] xtts falhou ({last_err!r}), fallback edge-tts", flush=True)

    raw = OUT_DIR / f"{_safe_tag(tag)}_raw.wav"
    try:
        await _edge_tts(text, raw)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"todos os TTS falharam (último: {last_err or e!r})") from e
    return raw
