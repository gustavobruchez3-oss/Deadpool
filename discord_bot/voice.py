"""TTS do bot: clone XTTS (clonado) com fallback pro edge-tts."""
import asyncio
import os
import re
import sys
from pathlib import Path

import remote

TTS_VOICE = os.getenv("TTS_VOICE", "pt-BR-AntonioNeural")
TTS_MODE = os.getenv("TTS_MODE", "xtts").strip().lower()
OUT_DIR = Path(os.getenv("VOICE_OUT_DIR", Path(__file__).parent / "audio_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

_MD = re.compile(r"[*_`#>~\[\]()]")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    t = _EMOJI.sub("", text)
    t = _MD.sub(" ", t)
    return _WS.sub(" ", t).strip()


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
    out = OUT_DIR / f"{tag}.wav"
    if remote.enabled():
        try:
            await remote.synthesize(text, str(out))
            if out.exists() and out.stat().st_size > 1000:
                return out
        except Exception as e:  # noqa: BLE001
            print(f"[voice] worker tts falhou, fallback edge-tts: {e!r}", flush=True)
        raw = OUT_DIR / f"{tag}_raw.wav"
        await _edge_tts(text, raw)
        return raw
    if TTS_MODE == "xtts":
        try:
            await asyncio.to_thread(_xtts, text, str(out))
            if out.exists() and out.stat().st_size > 1000:
                return out
        except Exception as e:  # noqa: BLE001
            print(f"[voice] xtts falhou, fallback edge-tts: {e!r}", flush=True)
    raw = OUT_DIR / f"{tag}_raw.wav"
    await _edge_tts(text, raw)
    return raw
