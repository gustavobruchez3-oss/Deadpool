"""Gera uma amostra da voz clonada do Deadpool (mesmo pipeline da call: multi-ref + voice_fx).

Uso (no PC com GPU e o .venv do projeto):
    .venv\\Scripts\\python.exe voz_teste.py
    .venv\\Scripts\\python.exe voz_teste.py "Fala tu, campeão!" testes\\minha_amostra.wav
    .venv\\Scripts\\python.exe voz_teste.py --sim     # mede similaridade com as referências

Toca sozinho no Windows (desligue com VOZ_TESTE_PLAY=0).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TEXT = (
    "E aí, verme! Sou eu, o Deadpool, o mercenário mais gostoso desse servidor. "
    "Agora eu falo na call, escuto vocês e ainda zombo da tua cara em tempo real. "
    "Bora pro próximo round?"
)


def speaker_similarity(out_path: Path) -> float:
    """Cosseno entre o embedding do locutor do áudio gerado e o embedding das referências."""
    import torch

    import clone_tts

    model = clone_tts._get_model().synthesizer.tts_model
    _, gen = model.get_conditioning_latents(
        audio_path=str(out_path),
        max_ref_length=30,
        gpt_cond_len=6,
        gpt_cond_chunk_len=6,
        sound_norm_refs=True,
    )
    _, ref = clone_tts._get_latents()
    return float(torch.nn.functional.cosine_similarity(gen, ref).item())


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--sim"]
    want_sim = "--sim" in sys.argv[1:]
    text = args[0].strip() if args and args[0].strip() else DEFAULT_TEXT
    out = Path(args[1]) if len(args) > 1 else ROOT / "testes" / "voz_deadpool.wav"
    out.parent.mkdir(parents=True, exist_ok=True)

    import clone_tts

    print(f"[voz_teste] referências ({len(clone_tts.SPEAKERS)}): {[p.name for p in clone_tts.SPEAKERS]}", flush=True)
    print(f"[voz_teste] gerando {out} ...", flush=True)
    clone_tts.synthesize(text, str(out))
    size = out.stat().st_size if out.exists() else 0
    if size <= 1000:
        raise SystemExit(f"[voz_teste] falhou: arquivo vazio/ausente ({out})")
    print(f"[voz_teste] OK: {out} ({size} bytes)", flush=True)
    if want_sim:
        print(f"[voz_teste] similaridade de locutor (cosseno vs refs): {speaker_similarity(out):.3f}", flush=True)

    if os.name == "nt" and os.getenv("VOZ_TESTE_PLAY", "1") == "1":
        try:
            import winsound

            print("[voz_teste] tocando...", flush=True)
            winsound.PlaySound(str(out), winsound.SND_FILENAME)
        except Exception as e:  # noqa: BLE001
            print(f"[voz_teste] não consegui tocar automaticamente: {e!r}", flush=True)


if __name__ == "__main__":
    main()
