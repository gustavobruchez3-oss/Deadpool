"""Teste zero-shot XTTS v2 com a voz do dataset."""
import os
import sys
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

from TTS.api import TTS

ROOT = Path(__file__).resolve().parent
speaker = ROOT / "dataset" / (sys.argv[2] if len(sys.argv) > 2 else "clip_033.wav")
out = ROOT / "testes" / "xtts_deadpool.wav"
out.parent.mkdir(exist_ok=True)

text = sys.argv[1] if len(sys.argv) > 1 else (
    "E aí, verme! Sou eu, o Deadpool, o mercenário mais gostoso desse servidor. "
    "Bom, pelo menos o mais gostoso que eu conheço. Quer que eu fale mais alguma coisa?"
)

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
tts.tts_to_file(text=text, speaker_wav=str(speaker), language="pt", file_path=str(out))
print("OK", out, out.stat().st_size, "bytes")
