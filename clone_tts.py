"""TTS com o timbre clonado (XTTS v2 zero-shot). Modelo fica carregado entre chamadas."""
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("COQUI_TOS_AGREED", "1")

# Referências do Deadpool: primeiro a pasta limpa/ranqueada (build_refs.py), depois a
# multi-ref antiga e, por último, um clipe solto do dataset.
def _dir_refs(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    manifest = path / "refs.txt"
    if manifest.is_file():
        names = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        refs = [path / n for n in names if (path / n).is_file()]
        if refs:
            return refs
    return sorted(path.glob("clip_*.wav"))


_env_refs = os.getenv("CLONE_REFS", "").strip()
_env_dir = os.getenv("CLONE_REF_DIR", "").strip()
if _env_refs:
    SPEAKERS = [ROOT / p.strip() for p in _env_refs.replace(";", ",").split(",") if p.strip()]
elif _env_dir and _dir_refs(ROOT / _env_dir):
    SPEAKERS = _dir_refs(ROOT / _env_dir)
elif _dir_refs(ROOT / "refs" / "dp_match"):
    SPEAKERS = _dir_refs(ROOT / "refs" / "dp_match")
elif _dir_refs(ROOT / "refs" / "dp_multiref"):
    SPEAKERS = _dir_refs(ROOT / "refs" / "dp_multiref")
else:
    SPEAKERS = [ROOT / "dataset" / os.getenv("CLONE_REF", "clip_033.wav")]

SPEAKER = SPEAKERS[0]
COND_LEN = int(os.getenv("CLONE_COND_LEN", "30"))
COND_CHUNK_LEN = int(os.getenv("CLONE_COND_CHUNK_LEN", "6"))
TEMP = float(os.getenv("CLONE_TEMPERATURE", "0.68"))
TOP_K = int(os.getenv("CLONE_TOP_K", "50"))
TOP_P = float(os.getenv("CLONE_TOP_P", "0.85"))
REP_PEN = float(os.getenv("CLONE_REP_PEN", "2.2"))
DEVICE = os.getenv("CLONE_DEVICE", "cuda").strip() or "cuda"
MODEL_DIR = os.getenv("CLONE_MODEL_DIR", "").strip()
USE_FX = os.getenv("VOICE_FX", "1").strip() != "0"

_lock = threading.Lock()
_tts = None
_latents = None


def _get_model():
    global _tts
    if _tts is None:
        from TTS.api import TTS

        if MODEL_DIR:
            d = Path(MODEL_DIR)
            _tts = TTS(model_path=str(d / "model.pth"), config_path=str(d / "config.json"))
        else:
            _tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        _tts = _tts.to(DEVICE)
    return _tts


def _get_latents():
    """Latentes do speaker de referência: calcula uma vez só, economiza ~1s por fala."""
    global _latents
    if _latents is None:
        missing = [str(p) for p in SPEAKERS if not p.exists()]
        if missing:
            raise FileNotFoundError(f"referências de voz não encontradas: {missing}")
        tts = _get_model()
        model = tts.synthesizer.tts_model
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[str(p) for p in SPEAKERS],
            max_ref_length=30,
            gpt_cond_len=COND_LEN,
            gpt_cond_chunk_len=COND_CHUNK_LEN,
            sound_norm_refs=True,
        )
        _latents = (gpt_cond_latent, speaker_embedding)
    return _latents


def warmup() -> None:
    """Carrega modelo + latentes e faz uma inferência curta (aquece kernels CUDA)."""
    with _lock:
        tts = _get_model()
        gpt_cond_latent, speaker_embedding = _get_latents()
        try:
            model = tts.synthesizer.tts_model
            model.inference(
                text="Oi.",
                language="pt",
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                max_new_tokens=16,
                enable_text_splitting=False,
                **_params(),
            )
        except Exception as e:  # noqa: BLE001
            print(f"[xtts] warmup infer falhou: {e!r}", flush=True)


def _params() -> dict:
    return dict(
        temperature=TEMP,
        top_k=TOP_K,
        top_p=TOP_P,
        repetition_penalty=REP_PEN,
        speed=float(os.getenv("TTS_SPEED", "1.02")),
    )


def stream(text: str):
    """Gera a fala em chunks (24kHz float32) — o primeiro chunk sai em ~0.6s."""
    import numpy as np
    import torch

    import voice_fx

    if not (text or "").strip():
        raise ValueError("texto vazio")
    with _lock:
        tts = _get_model()
        gpt_cond_latent, speaker_embedding = _get_latents()
        model = tts.synthesizer.tts_model
        fx = voice_fx.StreamFX(24000) if USE_FX else None
        chunks = model.inference_stream(
            text=text,
            language="pt",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            **_params(),
        )
        # trava de segurança contra loop do GPT (áudio 2x maior que o texto pediria)
        max_samples = int(max(3.5, len(text) * 0.16 + 2.0) * 24000)
        total = 0
        for ch in chunks:
            if isinstance(ch, torch.Tensor):
                ch = ch.detach().cpu().numpy()
            total += len(ch)
            if fx is not None:
                yield fx.process(ch)
            else:
                yield np.asarray(ch, dtype=np.float32).reshape(-1)
            if total >= max_samples:
                break


def synthesize(text: str, out_path: str) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    import voice_fx

    if not (text or "").strip():
        raise ValueError("texto vazio")
    with _lock:
        tts = _get_model()
        gpt_cond_latent, speaker_embedding = _get_latents()
        model = tts.synthesizer.tts_model
        out = model.inference(
            text=text,
            language="pt",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            **_params(),
        )
        wav = out["wav"]
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype="float32")
        if USE_FX:
            wav = voice_fx.apply_fx(wav, 24000)
        else:
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak > 0:
                wav = wav * (0.92 / peak)
        sf.write(out_path, wav, 24000)
