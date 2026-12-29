"""TTS com o timbre clonado (XTTS v2 zero-shot). Modelo fica carregado entre chamadas."""
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("COQUI_TOS_AGREED", "1")

# Várias referências limpas do Deadpool (latentes multi-clip = timbre muito mais fiel).
_DEFAULT_REFS = [
    ROOT / "refs" / "dp_multiref" / f
    for f in ("clip_039.wav", "clip_031.wav", "clip_025.wav", "clip_033.wav", "clip_050.wav", "clip_074.wav")
]
_env_refs = os.getenv("CLONE_REFS", "").strip()
if _env_refs:
    SPEAKERS = [ROOT / p.strip() for p in _env_refs.replace(";", ",").split(",") if p.strip()]
elif all(p.exists() for p in _DEFAULT_REFS):
    SPEAKERS = _DEFAULT_REFS
else:
    SPEAKERS = [ROOT / "dataset" / os.getenv("CLONE_REF", "clip_033.wav")]

SPEAKER = SPEAKERS[0]
COND_LEN = int(os.getenv("CLONE_COND_LEN", "30"))
TEMP = float(os.getenv("CLONE_TEMPERATURE", "0.68"))
TOP_K = int(os.getenv("CLONE_TOP_K", "50"))
TOP_P = float(os.getenv("CLONE_TOP_P", "0.85"))
REP_PEN = float(os.getenv("CLONE_REP_PEN", "2.2"))

_lock = threading.Lock()
_tts = None
_latents = None


def _get_model():
    global _tts
    if _tts is None:
        from TTS.api import TTS

        _tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
    return _tts


def _get_latents():
    """Latentes do speaker de referência: calcula uma vez só, economiza ~1s por fala."""
    global _latents
    if _latents is None:
        tts = _get_model()
        model = tts.synthesizer.tts_model
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[str(p) for p in SPEAKERS],
            max_ref_length=30,
            gpt_cond_len=COND_LEN,
            gpt_cond_chunk_len=6,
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

    with _lock:
        tts = _get_model()
        gpt_cond_latent, speaker_embedding = _get_latents()
        model = tts.synthesizer.tts_model
        fx = voice_fx.StreamFX(24000)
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
            yield fx.process(ch)
            if total >= max_samples:
                break


def synthesize(text: str, out_path: str) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    import voice_fx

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
        wav = voice_fx.apply_fx(np.asarray(wav, dtype="float32"), 24000)
        sf.write(out_path, wav, 24000)
